"""Device abstraction layer: ADB (using BBChannel's bundled adb) and optional MuMu12 IPC."""
from __future__ import annotations

import ctypes
import logging
import os
import random
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from config import AppConfig

log = logging.getLogger("fgo_ai.device")

BASE_W = 1920
BASE_H = 1080


class CoordMapper:
    """Maps 1920x1080 logical coordinates to actual device resolution with letterbox support."""

    def __init__(self, width: int, height: int) -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        ratio = self.width / self.height
        base_ratio = BASE_W / BASE_H
        if abs(ratio - base_ratio) < 1e-3:
            self.scale = self.width / BASE_W
            self.dx = 0.0
            self.dy = 0.0
        elif ratio > base_ratio:
            # Wider than 16:9 (pillbox horizontal offset)
            self.scale = self.height / BASE_H
            self.dx = (self.width - BASE_W * self.scale) / 2.0
            self.dy = 0.0
        else:
            # Taller than 16:9 (letterbox vertical offset)
            self.scale = self.width / BASE_W
            self.dx = 0.0
            self.dy = (self.height - BASE_H * self.scale) / 2.0

    def pt_to_device(self, x: float, y: float) -> Tuple[int, int]:
        rx = int(round(x * self.scale + self.dx))
        ry = int(round(y * self.scale + self.dy))
        rx = max(0, min(self.width - 1, rx))
        ry = max(0, min(self.height - 1, ry))
        return rx, ry

    def rect_to_device(self, rect: Sequence[int]) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = rect
        dx1, dy1 = self.pt_to_device(x1, y1)
        dx2, dy2 = self.pt_to_device(x2, y2)
        return dx1, dy1, max(dx1 + 1, dx2), max(dy1 + 1, dy2)

    def normalize_screen(self, screen: np.ndarray) -> np.ndarray:
        """Crop letterbox/pillarbox and resize any screen to canonical 1920x1080 BGR."""
        h, w = screen.shape[:2]
        if w == BASE_W and h == BASE_H:
            return screen
        if w != self.width or h != self.height:
            self.__init__(w, h)
        x1 = int(round(self.dx))
        y1 = int(round(self.dy))
        x2 = int(round(self.width - self.dx))
        y2 = int(round(self.height - self.dy))
        cropped = screen[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        return cv2.resize(cropped, (BASE_W, BASE_H), interpolation=cv2.INTER_LINEAR)


class BaseDevice(ABC):
    def __init__(self, jitter_px: int = 6, action_delay: float = 0.25, dry_run: bool = False) -> None:
        self.jitter_px = max(0, int(jitter_px))
        self.action_delay = max(0.0, float(action_delay))
        self.dry_run = dry_run
        self.mapper = CoordMapper(BASE_W, BASE_H)

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def raw_snapshot(self) -> np.ndarray:
        """Return raw BGR image at native device resolution."""
        ...

    @abstractmethod
    def raw_touch(self, x: int, y: int) -> None:
        ...

    @abstractmethod
    def raw_swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None:
        ...

    def close(self) -> None:
        pass

    def snapshot(self) -> np.ndarray:
        """Capture and normalize to canonical 1920x1080 BGR image."""
        raw = self.raw_snapshot()
        h, w = raw.shape[:2]
        if w < h:
            # Auto-rotate portrait captures to landscape if needed
            raw = cv2.rotate(raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
            h, w = raw.shape[:2]
        if w != self.mapper.width or h != self.mapper.height:
            self.mapper = CoordMapper(w, h)
        return self.mapper.normalize_screen(raw)

    def touch(self, x: float, y: float, delay: Optional[float] = None) -> None:
        """Touch logical 1920x1080 coordinate (with slight random jitter)."""
        jx = x + random.randint(-self.jitter_px, self.jitter_px) if self.jitter_px else x
        jy = y + random.randint(-self.jitter_px, self.jitter_px) if self.jitter_px else y
        dx, dy = self.mapper.pt_to_device(jx, jy)
        if self.dry_run:
            log.info("[DRY-RUN] touch logical=(%.0f, %.0f) -> device=(%d, %d)", x, y, dx, dy)
        else:
            self.raw_touch(dx, dy)
        time.sleep(self.action_delay if delay is None else delay)

    def touch_rect(self, rect: Sequence[int], delay: Optional[float] = None) -> None:
        """Touch center of logical [x1, y1, x2, y2] rectangle."""
        cx = (rect[0] + rect[2]) / 2.0
        cy = (rect[1] + rect[3]) / 2.0
        self.touch(cx, cy, delay=delay)

    def swipe(self, x1: float, y1: float, x2: float, y2: float, duration_ms: int = 350, delay: Optional[float] = None) -> None:
        dx1, dy1 = self.mapper.pt_to_device(x1, y1)
        dx2, dy2 = self.mapper.pt_to_device(x2, y2)
        if self.dry_run:
            log.info("[DRY-RUN] swipe (%d,%d)->(%d,%d) %dms", dx1, dy1, dx2, dy2, duration_ms)
        else:
            self.raw_swipe(dx1, dy1, dx2, dy2, duration_ms=duration_ms)
        time.sleep(self.action_delay if delay is None else delay)


class AdbDevice(BaseDevice):
    """ADB device backend reusing BBChannel's bundled adb.exe."""

    def __init__(
        self,
        serial: str,
        adb_path: str,
        jitter_px: int = 6,
        action_delay: float = 0.25,
        dry_run: bool = False,
    ) -> None:
        super().__init__(jitter_px=jitter_px, action_delay=action_delay, dry_run=dry_run)
        self.serial = serial
        self.adb_path = adb_path
        self._use_raw_screencap = True

    def _run(self, args: Sequence[str], timeout: float = 15.0, binary: bool = False) -> bytes:
        cmd = [self.adb_path]
        if self.serial and args[0] not in ("connect", "disconnect", "devices", "start-server", "kill-server"):
            cmd.extend(["-s", self.serial])
        cmd.extend(args)
        creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            creationflags=creation_flags,
        )
        if proc.returncode != 0 and not binary:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            out = proc.stdout.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"ADB 命令失败 ({' '.join(cmd)}): {err or out}")
        return proc.stdout

    def _is_online_in_devices(self, devices_out: str) -> bool:
        for line in devices_out.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == self.serial and parts[1] == "device":
                return True
        return False

    def connect(self) -> None:
        log.info("使用 ADB 连接设备: %s (adb=%s)", self.serial, self.adb_path)
        if ":" in self.serial:
            out = self._run(["connect", self.serial]).decode("utf-8", errors="ignore").strip()
            log.info("adb connect 输出: %s", out)
        devices_out = self._run(["devices"]).decode("utf-8", errors="ignore")
        if not self._is_online_in_devices(devices_out) and ":" in self.serial:
            # Stale MuMu ADB sockets frequently stay stuck in 'offline' even though `adb connect` says
            # 'already connected'. Explicitly disconnect + reconnect (and kill-server as last resort).
            log.warning("⚠️ 检测到设备 %s 离线/异常，尝试 adb disconnect + 重连自愈...", self.serial)
            try:
                self._run(["disconnect", self.serial], timeout=8.0)
            except Exception:
                pass
            time.sleep(0.4)
            try:
                out2 = self._run(["connect", self.serial], timeout=10.0).decode("utf-8", errors="ignore").strip()
                log.info("adb 重连输出: %s", out2)
            except Exception:
                pass
            time.sleep(0.4)
            devices_out = self._run(["devices"]).decode("utf-8", errors="ignore")
            if not self._is_online_in_devices(devices_out):
                log.warning("⚠️ disconnect 重连后仍离线，尝试重启 adb server 并重连 %s...", self.serial)
                try:
                    self._run(["kill-server"], timeout=8.0)
                except Exception:
                    pass
                time.sleep(0.8)
                try:
                    out3 = self._run(["connect", self.serial], timeout=12.0).decode("utf-8", errors="ignore").strip()
                    log.info("adb kill-server 后重连输出: %s", out3)
                except Exception:
                    pass
                time.sleep(0.5)
                devices_out = self._run(["devices"]).decode("utf-8", errors="ignore")
        if not self._is_online_in_devices(devices_out):
            raise RuntimeError(
                f"未检测到在线设备 {self.serial}。\n当前 adb devices:\n{devices_out}\n"
                "请确认模拟器已启动并开启了 ADB 调试。"
            )
        img = self.raw_snapshot()
        h, w = img.shape[:2]
        self.mapper = CoordMapper(w, h)
        log.info("ADB 连接成功，设备原始分辨率: %dx%d", w, h)

    def raw_snapshot(self) -> np.ndarray:
        # Fast path: uncompressed raw RGBA screencap (~150-250ms, 6x faster than PNG '-p')
        if self._use_raw_screencap:
            try:
                raw_bytes = self._run(["exec-out", "screencap"], timeout=8.0, binary=True)
                if raw_bytes and len(raw_bytes) >= 16:
                    w = int.from_bytes(raw_bytes[0:4], "little")
                    h = int.from_bytes(raw_bytes[4:8], "little")
                    fmt = int.from_bytes(raw_bytes[8:12], "little")
                    if 320 <= w <= 4096 and 240 <= h <= 4096 and fmt == 1:
                        expected = w * h * 4
                        for hdr_len in (16, 12):
                            if len(raw_bytes) >= hdr_len + expected:
                                rgba = np.frombuffer(raw_bytes, dtype=np.uint8, count=expected, offset=hdr_len).reshape((h, w, 4))
                                return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            except subprocess.TimeoutExpired:
                log.warning("ADB raw screencap 超时，自动切换为更稳定的 PNG screencap 模式")
                self._use_raw_screencap = False
            except Exception as e:
                log.debug("ADB raw screencap 失败 (%s)，回退 PNG 模式", e)
                self._use_raw_screencap = False

        # Fallback: standard PNG screencap with 1 automatic reconnect retry on transient timeout
        last_err: Optional[Exception] = None
        for attempt in (1, 2):
            try:
                png_bytes = self._run(["exec-out", "screencap", "-p"], timeout=12.0, binary=True)
                if not png_bytes:
                    raise RuntimeError("adb exec-out screencap 返回空数据")
                arr = np.frombuffer(png_bytes, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    arr = np.frombuffer(png_bytes.replace(b"\r\n", b"\n"), dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError("无法解码 ADB 截屏图像")
                return img
            except (subprocess.TimeoutExpired, RuntimeError) as e:
                last_err = e
                if attempt == 1:
                    log.warning("ADB 截屏偶发超时/失败 (%s)，尝试重连并重试...", e)
                    if ":" in self.serial:
                        try:
                            self._run(["connect", self.serial], timeout=5.0)
                        except Exception:
                            pass
                    time.sleep(0.6)
        raise RuntimeError(f"ADB 截屏连续失败: {last_err}")

    def raw_touch(self, x: int, y: int) -> None:
        self._run(["shell", "input", "tap", str(x), str(y)], timeout=8.0)

    def raw_swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None:
        self._run(
            ["shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(duration_ms)],
            timeout=10.0,
        )


class MuMuDevice(BaseDevice):
    """High-speed MuMu12/MuMu5 IPC device via external_renderer_ipc.dll."""

    def __init__(
        self,
        install_path: str,
        emulator_index: int = 0,
        pkg: str = "com.bilibili.fatego",
        jitter_px: int = 6,
        action_delay: float = 0.25,
        dry_run: bool = False,
    ) -> None:
        super().__init__(jitter_px=jitter_px, action_delay=action_delay, dry_run=dry_run)
        self.install_path = Path(install_path)
        self.emulator_index = emulator_index
        self.pkg = pkg
        self._dll = None
        self._handle: int = 0
        self._display_id: int = 0
        self._w = ctypes.c_int(0)
        self._h = ctypes.c_int(0)
        self._buf = None
        self._buf_size = 0

    def _find_dll(self) -> Path:
        candidates = [
            self.install_path / "shell" / "sdk" / "external_renderer_ipc.dll",
            self.install_path / "nx_device" / "12.0" / "shell" / "sdk" / "external_renderer_ipc.dll",
            self.install_path / "sdk" / "external_renderer_ipc.dll",
        ]
        for c in candidates:
            if c.is_file():
                return c
        raise FileNotFoundError(f"在 {self.install_path} 下未找到 external_renderer_ipc.dll")

    def connect(self) -> None:
        if self._dll is None:
            dll_path = self._find_dll()
            log.info("加载 MuMu 高速 IPC DLL: %s", dll_path)
            dll = ctypes.CDLL(str(dll_path))
            dll.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
            dll.nemu_connect.restype = ctypes.c_int
            dll.nemu_disconnect.argtypes = [ctypes.c_int]
            dll.nemu_get_display_id.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
            dll.nemu_get_display_id.restype = ctypes.c_int
            dll.nemu_capture_display.argtypes = [
                ctypes.c_int, ctypes.c_uint, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
            ]
            dll.nemu_capture_display.restype = ctypes.c_int
            dll.nemu_input_event_touch_down.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            dll.nemu_input_event_touch_down.restype = ctypes.c_int
            dll.nemu_input_event_touch_up.argtypes = [ctypes.c_int, ctypes.c_int]
            dll.nemu_input_event_touch_up.restype = ctypes.c_int
            self._dll = dll
        self._bind_handle_and_buffer()

    def _bind_handle_and_buffer(self) -> None:
        assert self._dll is not None
        dll = self._dll
        self.close()
        handle = dll.nemu_connect(str(self.install_path), self.emulator_index)
        if handle == 0:
            raise RuntimeError(f"MuMu nemu_connect 失败 (path={self.install_path}, index={self.emulator_index})")
        self._handle = handle

        did = dll.nemu_get_display_id(handle, self.pkg.encode("utf-8"), 0)
        cand_ids = [did, 0] if did > 0 else [0]
        bound_did: Optional[int] = None
        for cid in cand_ids:
            self._w = ctypes.c_int(0)
            self._h = ctypes.c_int(0)
            ret = dll.nemu_capture_display(
                self._handle, cid, 0, ctypes.byref(self._w), ctypes.byref(self._h), None
            )
            if ret == 0 and self._w.value > 0 and self._h.value > 0:
                bound_did = cid
                break
        if bound_did is None:
            self.close()
            raise RuntimeError("MuMu nemu_capture_display 查询分辨率失败")

        self._display_id = bound_did
        self._buf_size = self._w.value * self._h.value * 4
        self._buf = (ctypes.c_ubyte * self._buf_size)()
        self.mapper = CoordMapper(self._w.value, self._h.value)
        log.info("MuMu IPC 连接成功: handle=%d display=%d %dx%d", handle, self._display_id, self._w.value, self._h.value)

    def reconnect(self) -> None:
        """Tear down stale RPC handle (e.g. after MuMu/tab restart, rpc error 1722) and reconnect."""
        log.warning("🔄 MuMu IPC 句柄已失效（模拟器或游戏标签可能重启），正在自动重连...")
        self.connect()

    def raw_snapshot(self) -> np.ndarray:
        assert self._dll is not None and self._buf is not None
        ret = self._dll.nemu_capture_display(
            self._handle, self._display_id, self._buf_size,
            ctypes.byref(self._w), ctypes.byref(self._h), self._buf
        )
        if ret != 0:
            # RPC error 1722 / stale handle after MuMu or app-tab restart -> auto-reconnect once
            self.reconnect()
            assert self._buf is not None
            ret = self._dll.nemu_capture_display(
                self._handle, self._display_id, self._buf_size,
                ctypes.byref(self._w), ctypes.byref(self._h), self._buf
            )
            if ret != 0:
                raise RuntimeError(f"MuMu 截屏失败 (ret={ret})")
        needed = self._w.value * self._h.value * 4
        if needed > 0 and needed != self._buf_size:
            self._buf_size = needed
            self._buf = (ctypes.c_ubyte * self._buf_size)()
            self.mapper = CoordMapper(self._w.value, self._h.value)
            ret = self._dll.nemu_capture_display(
                self._handle, self._display_id, self._buf_size,
                ctypes.byref(self._w), ctypes.byref(self._h), self._buf
            )
            if ret != 0:
                raise RuntimeError(f"MuMu 分辨率变更后截屏失败 (ret={ret})")
        rgba = np.frombuffer(self._buf, dtype=np.uint8).reshape((self._h.value, self._w.value, 4))
        # MuMu returns bottom-up RGBA
        bgr = cv2.cvtColor(np.flipud(rgba), cv2.COLOR_RGBA2BGR)
        return bgr

    def raw_touch(self, x: int, y: int) -> None:
        assert self._dll is not None
        ret = self._dll.nemu_input_event_touch_down(self._handle, self._display_id, x, y)
        if ret != 0:
            self.reconnect()
            self._dll.nemu_input_event_touch_down(self._handle, self._display_id, x, y)
        time.sleep(0.03)
        self._dll.nemu_input_event_touch_up(self._handle, self._display_id)

    def raw_swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None:
        assert self._dll is not None
        steps = max(5, duration_ms // 25)
        ret = self._dll.nemu_input_event_touch_down(self._handle, self._display_id, x1, y1)
        if ret != 0:
            self.reconnect()
            self._dll.nemu_input_event_touch_down(self._handle, self._display_id, x1, y1)
        for i in range(1, steps + 1):
            t = i / steps
            cx = int(round(x1 + (x2 - x1) * t))
            cy = int(round(y1 + (y2 - y1) * t))
            self._dll.nemu_input_event_touch_down(self._handle, self._display_id, cx, cy)
            time.sleep(duration_ms / 1000.0 / steps)
        self._dll.nemu_input_event_touch_up(self._handle, self._display_id)

    def close(self) -> None:
        if self._dll is not None and self._handle:
            try:
                self._dll.nemu_disconnect(self._handle)
            except Exception:
                pass
            self._handle = 0


def auto_detect_mumu_install_path() -> Optional[str]:
    """Auto-locate MuMu12 / MuMu5 install directory from running processes or standard install paths."""
    try:
        import psutil
        for proc in psutil.process_iter(["name", "exe"]):
            name = (proc.info.get("name") or "").lower()
            if name in ("mumunxdevice.exe", "mumuplayer.exe", "mumunxmain.exe", "mumumanager.exe"):
                exe = proc.info.get("exe") or ""
                if not exe:
                    continue
                p = Path(exe).resolve()
                ancestors = [a for a in [p.parent, *p.parents[:5]] if a.name.lower() not in ("shell", "sdk", "nx_main")]
                # Pass 1: prefer MuMu5/nx_device root (e.g. D:\Program Files\Netease\MuMu) over inner ...\12.0 dir
                for anc in ancestors:
                    if (anc / "nx_device" / "12.0" / "shell" / "sdk" / "external_renderer_ipc.dll").is_file():
                        return str(anc)
                # Pass 2: classic MuMu12 layout (<root>/shell/sdk/external_renderer_ipc.dll)
                for anc in ancestors:
                    if (anc / "shell" / "sdk" / "external_renderer_ipc.dll").is_file():
                        return str(anc)
    except Exception:
        pass

    for drive in ("C", "D", "E", "F"):
        for cand in (
            Path(f"{drive}:/Program Files/Netease/MuMu"),
            Path(f"{drive}:/Program Files/Netease/MuMuPlayer-12.0"),
            Path(f"{drive}:/Program Files/Netease/MuMu Player 12"),
        ):
            if cand.is_dir():
                for rel in (
                    Path("shell/sdk/external_renderer_ipc.dll"),
                    Path("nx_device/12.0/shell/sdk/external_renderer_ipc.dll"),
                ):
                    if (cand / rel).is_file():
                        return str(cand)
    return None


def create_device(cfg: AppConfig, dry_run: bool = False) -> BaseDevice:
    backend = (cfg.device.backend or "auto").lower().strip()
    if backend in ("auto", "mumu"):
        mumu_path = (cfg.device.mumu_install_path or "").strip() or (auto_detect_mumu_install_path() or "")
        if mumu_path:
            try:
                dev = MuMuDevice(
                    install_path=mumu_path,
                    emulator_index=cfg.device.mumu_index,
                    pkg=cfg.device.mumu_pkg,
                    jitter_px=cfg.device.touch_jitter_px,
                    action_delay=cfg.device.action_delay,
                    dry_run=dry_run,
                )
                dev.connect()
                log.info("⚡ 已启用 MuMu 内存高速 IPC 模式（截屏 ~17ms / 点击 ~30ms）！")
                return dev
            except Exception as e:
                log.warning("MuMu IPC 连接失败 (%s)，自动回退到高速 Raw ADB 模式...", e)

    adb_dev = AdbDevice(
        serial=cfg.device.adb_serial,
        adb_path=cfg.resolve_adb_path(),
        jitter_px=cfg.device.touch_jitter_px,
        action_delay=cfg.device.action_delay,
        dry_run=dry_run,
    )
    adb_dev.connect()
    return adb_dev
