"""BBChannel + AI Co-Pilot Supervisor (bbc_supervisor.py).

Non-invasively docks a floating "AI接管" toggle onto the BBChannel window:
- Normally lets BBChannel run native high-speed farming (0 Token).
- Automatically intercepts BBChannel error dialogs (e.g. 队伍配置错误 / 编制限制 / 超时)
  AND proactively detects blocked FGO formation screens (编制限制 / 先发成员不足) before BBC times out.
- Hands the single unsupported quest to our AI Interlude Engine.
- Automatically resumes BBChannel's native farming once that quest finishes!
"""
from __future__ import annotations

import argparse
import ctypes
import logging
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# Enable Windows Per-Monitor DPI Awareness V2 BEFORE Tk/Win32 calls so GetWindowRect/ClientToScreen/SetCursorPos
# stay 1:1 in true physical pixels even after closing laptop lid or switching between mixed-DPI monitors!
try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

import cv2
import numpy as np
import psutil
import win32api
import win32con
import win32gui
import win32process
import win32ui

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai_agent import FGOAIAgent, currency_symbol
from battle_engine import InterludeRunner
from config import APP_DIR, DEFAULT_CONFIG_PATH, AppConfig, load_config, save_default_config
from device import BaseDevice, create_device
from vision import (
    BTN_MODAL_EXIT,
    BTN_RECONNECT,
    Scene,
    VisionEngine,
    classify_stage_top_quest,
    frame_diff_score,
    imread_unicode,
)

log = logging.getLogger("fgo_ai.supervisor")

BBC_PROC_NAMES = {"bbchannel.exe", "bbchannel_debug.exe"}

INTENTIONAL_STOP_KEYWORDS = (
    "已完成设定次数",
    "体力消耗完",
    "设定种类的苹果已用完",
    "没有可用的苹果",
    "羁绊满级",
    "掉落礼装",
    "用户退出",
    "脚本正常结束",
)

RECOVERABLE_ERROR_KEYWORDS = (
    "编制限制",
    "队伍配置错误",
    "等待目标图像超时",
    "等待超时",
    "超时",
    "WaitTimeOut",
    "out of time",
    "Traceback",
    "Error:",
    "Exception",
    "未检测到可执行关卡",
    "NP检测出错",
    "指令卡检测出错",
    "未识别到",
    "当前界面未检测到刷本阶段",
    "该助战不存在",
    "该支援角色不存在",
    "支援角色不存在",
    "助战不存在",
    "不存在",
    "已失效",
    "助战",
    "刷本模式",
    "御主技能",
)


@dataclass
class DialogInfo:
    hwnd: int
    title: str
    body: str
    buttons: List[Tuple[int, str]]  # (child_hwnd, button_text)


def classify_bbc_dialog(title: str, body: str) -> Tuple[str, str]:
    """Classify a BBChannel popup dialog into (action, button_preference).

    Returns:
      - ("takeover", "cancel"|"ok"|"no"): dismiss BBC popup and hand off current quest to AI
      - ("intentional_stop", "ignore"): normal farming completion, do NOT auto-takeover
      - ("ignore", ""): unrelated dialog
    """
    t = (title or "").strip()
    b = (body or "").strip()

    if "队伍配置错误" in t:
        return "takeover", "cancel"
    if "助战排序不符合" in t:
        return "takeover", "no"

    # Explicit error / timeout / traceback ALWAYS triggers takeover,
    # even though BBChannel prepends "页面0任务结束!" to every stop dialog!
    if any(kw in b for kw in RECOVERABLE_ERROR_KEYWORDS):
        return "takeover", "ok"

    # Normal completion / resource exhaustion (with NO error keywords) -> leave for user
    if any(kw in b for kw in INTENTIONAL_STOP_KEYWORDS) or any(kw in t for kw in ("任务结束",)):
        return "intentional_stop", "ignore"

    if any(kw in t for kw in ("脚本停止", "警告", "错误")):
        return "takeover", "ok"

    return "ignore", ""


class BBCWindowController:
    """Finds and interacts with a running BBChannel.exe window via Win32 API."""

    def __init__(self, assets_dir: Optional[Path] = None) -> None:
        self._start_tmpl: Optional[np.ndarray] = None
        self._stop_tmpl: Optional[np.ndarray] = None
        if assets_dir is not None:
            ui_dir = Path(assets_dir) / "UIimage"
            self._start_tmpl = imread_unicode(ui_dir / "start.png", cv2.IMREAD_GRAYSCALE)
            self._stop_tmpl = imread_unicode(ui_dir / "stop.png", cv2.IMREAD_GRAYSCALE)

    def find_bbc_pid_and_main_hwnd(self) -> Tuple[Optional[int], Optional[int]]:
        """Locate BBChannel process PID and its main Tk window HWND."""
        bbc_pids = set()
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                name = (proc.info.get("name") or "").lower()
                if name in BBC_PROC_NAMES:
                    bbc_pids.add(int(proc.info["pid"]))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if not bbc_pids:
            return None, None

        candidates: List[Tuple[int, int, int]] = []  # (area, pid, hwnd)

        def enum_cb(hwnd: int, _: object) -> bool:
            try:
                if not win32gui.IsWindowVisible(hwnd):
                    return True
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid not in bbc_pids:
                    return True
                cls = win32gui.GetClassName(hwnd)
                title = win32gui.GetWindowText(hwnd)
                if cls == "#32770":
                    return True
                if title in ("助战设置及刷本类型确认", "简/繁中服请在游戏中关闭字幕"):
                    return True
                if win32gui.IsIconic(hwnd):
                    # Minimized windows report (-32000, -32000, ...); inspect their normal placement rect instead
                    nl, nt, nr, nb = win32gui.GetWindowPlacement(hwnd)[4]
                    w, h = nr - nl, nb - nt
                else:
                    l, t, r, b = win32gui.GetWindowRect(hwnd)
                    w, h = r - l, b - t
                if w >= 500 and h >= 350:
                    candidates.append((w * h, pid, hwnd))
            except Exception:
                pass
            return True

        try:
            win32gui.EnumWindows(enum_cb, None)
        except Exception as e:
            log.debug("EnumWindows 偶发异常（已忽略）: %s", e)
        if not candidates:
            return next(iter(bbc_pids)), None
        candidates.sort(reverse=True)
        _, best_pid, best_hwnd = candidates[0]
        return best_pid, best_hwnd

    def find_bbc_dialogs(self, bbc_pid: int) -> List[DialogInfo]:
        """Find visible Win32 MessageBox dialogs (#32770) owned by BBChannel."""
        dialogs: List[DialogInfo] = []

        def enum_top(hwnd: int, _: object) -> bool:
            try:
                if not win32gui.IsWindowVisible(hwnd):
                    return True
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid != bbc_pid:
                    return True
                cls = win32gui.GetClassName(hwnd)
                if cls != "#32770":
                    return True
                title = win32gui.GetWindowText(hwnd)
                statics: List[str] = []
                buttons: List[Tuple[int, str]] = []

                def enum_child(ch: int, __: object) -> bool:
                    try:
                        ccls = win32gui.GetClassName(ch).lower()
                        ctext = win32gui.GetWindowText(ch).strip()
                        if ccls == "static" and ctext:
                            statics.append(ctext)
                        elif ccls == "button" and ctext:
                            buttons.append((ch, ctext))
                    except Exception:
                        pass
                    return True

                try:
                    win32gui.EnumChildWindows(hwnd, enum_child, None)
                except Exception:
                    pass
                dialogs.append(DialogInfo(hwnd=hwnd, title=title, body="\n".join(statics), buttons=buttons))
            except Exception:
                pass
            return True

        try:
            win32gui.EnumWindows(enum_top, None)
        except Exception:
            pass
        return dialogs

    def find_named_tk_window(self, bbc_pid: int, title_substring: str) -> Optional[int]:
        found: List[int] = []

        def enum_top(hwnd: int, _: object) -> bool:
            try:
                if not win32gui.IsWindowVisible(hwnd):
                    return True
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid != bbc_pid:
                    return True
                if title_substring in win32gui.GetWindowText(hwnd):
                    found.append(hwnd)
            except Exception:
                pass
            return True

        try:
            win32gui.EnumWindows(enum_top, None)
        except Exception:
            pass
        return found[0] if found else None

    def capture_window_bgr(self, hwnd: int) -> Optional[np.ndarray]:
        """Capture a window's client image via PrintWindow for state inspection."""
        try:
            _, _, cw, ch = win32gui.GetClientRect(hwnd)
            if cw <= 0 or ch <= 0:
                return None
            hwnd_dc = win32gui.GetWindowDC(hwnd)
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            l, t, r, b = win32gui.GetWindowRect(hwnd)
            ww, wh = max(1, r - l), max(1, b - t)
            bmp.CreateCompatibleBitmap(mfc_dc, ww, wh)
            save_dc.SelectObject(bmp)
            # Try PW_RENDERFULLCONTENT (2) first; fall back to GDI PrintWindow (0) and BitBlt for Tkinter windows
            bgr = None
            for flags in (2, 0):
                ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), flags)
                raw = bmp.GetBitmapBits(True)
                img = np.frombuffer(raw, dtype=np.uint8).reshape((wh, ww, 4))
                cand = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                if float(np.mean(cand)) >= 5.0:
                    bgr = cand
                    break
            if bgr is None:
                save_dc.BitBlt((0, 0), (ww, wh), mfc_dc, (0, 0), win32con.SRCCOPY)
                raw = bmp.GetBitmapBits(True)
                img = np.frombuffer(raw, dtype=np.uint8).reshape((wh, ww, 4))
                cand = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                if float(np.mean(cand)) >= 5.0:
                    bgr = cand
            win32gui.DeleteObject(bmp.GetHandle())
            save_dc.DeleteDC()
            mfc_dc.DeleteDC()
            win32gui.ReleaseDC(hwnd, hwnd_dc)
            return bgr
        except Exception as e:
            log.debug("capture_window_bgr 失败: %s", e)
            return None

    def _match_start_stop_button(self, main_hwnd: int) -> Tuple[Optional[bool], Optional[Tuple[int, int]]]:
        """Multi-scale opaque-center match for BBChannel's circular 开始/停止 button.

        Returns (is_running, client_xy) where is_running is True='停止', False='开始', or None.
        Cropping [30:124, 30:124] avoids transparent corner bleed on the 154x154 RGBA icons.
        """
        if self._start_tmpl is None or self._stop_tmpl is None:
            return None, None
        bgr = self.capture_window_bgr(main_hwnd)
        if bgr is None:
            return None, None
        wh, ww = bgr.shape[:2]
        y0, x0 = int(wh * 0.70), int(ww * 0.35)
        roi = bgr[y0:wh, x0:int(ww * 0.65)]
        if roi.size == 0:
            return None, None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Crop opaque center square containing the bold '开始'/'停止' glyph
        sh, sw = self._start_tmpl.shape[:2]
        m = int(min(sh, sw) * 0.19)
        st_core = self._start_tmpl[m:sh - m, m:sw - m]
        sp_core = self._stop_tmpl[m:sh - m, m:sw - m]

        best_start, best_stop = -1.0, -1.0
        best_loc = (0, 0)
        best_sz = 95
        best_any = -1.0
        for sz in (55, 68, 82, 96, 112, 130):
            if gray.shape[0] < sz or gray.shape[1] < sz:
                continue
            r_st = cv2.matchTemplate(gray, cv2.resize(st_core, (sz, sz)), cv2.TM_CCOEFF_NORMED)
            r_sp = cv2.matchTemplate(gray, cv2.resize(sp_core, (sz, sz)), cv2.TM_CCOEFF_NORMED)
            _, vs, _, ls = cv2.minMaxLoc(r_st)
            _, vp, _, lp = cv2.minMaxLoc(r_sp)
            if float(vs) > best_start:
                best_start = float(vs)
            if float(vp) > best_stop:
                best_stop = float(vp)
            top_v, top_l = (float(vp), lp) if float(vp) >= float(vs) else (float(vs), ls)
            if top_v > best_any:
                best_any = top_v
                best_loc = top_l
                best_sz = sz

        log.debug("BBC 按钮状态检测: start=%.3f vs stop=%.3f (best_sz=%d)", best_start, best_stop, best_sz)
        if best_any < 0.48:
            return None, None
        wl, wt, _, _ = win32gui.GetWindowRect(main_hwnd)
        scr_x = wl + x0 + best_loc[0] + best_sz // 2
        scr_y = wt + y0 + best_loc[1] + best_sz // 2
        client_xy = win32gui.ScreenToClient(main_hwnd, (scr_x, scr_y))
        return (best_stop > best_start), client_xy

    def is_bbc_running(self, main_hwnd: int) -> Optional[bool]:
        """Determine whether BBChannel's circular button currently shows '停止' (True) or '开始' (False)."""
        running, _ = self._match_start_stop_button(main_hwnd)
        return running

    def dismiss_dialog(self, dlg: DialogInfo, preference: str = "ok") -> bool:
        """Click the desired button on a Win32 MessageBox without stealing mouse focus."""
        pref_map = {
            "cancel": ("取消", "cancel", "否", "no"),
            "no": ("否", "no", "取消", "cancel"),
            "ok": ("确定", "ok", "是", "yes", "关闭"),
        }
        wanted = pref_map.get(preference, ("确定", "ok"))
        target_btn: Optional[int] = None
        for btn_hwnd, btn_text in dlg.buttons:
            norm = btn_text.replace("&", "").strip().lower()
            if any(w in norm for w in wanted):
                target_btn = btn_hwnd
                break
        if target_btn is None and dlg.buttons:
            target_btn = dlg.buttons[-1][0] if preference in ("cancel", "no") else dlg.buttons[0][0]

        if target_btn is not None:
            try:
                win32gui.PostMessage(target_btn, win32con.BM_CLICK, 0, 0)
                return True
            except Exception as e:
                log.warning("BM_CLICK 失败 (%s)，尝试发送 WM_CLOSE", e)
        try:
            win32gui.PostMessage(dlg.hwnd, win32con.WM_CLOSE, 0, 0)
            return True
        except Exception:
            return False

    def _bring_to_foreground(self, hwnd: int) -> None:
        """Reliably bring a window to the foreground even when called from a background process."""
        try:
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            fg = win32gui.GetForegroundWindow()
            fg_tid = win32process.GetWindowThreadProcessId(fg)[0] if fg else 0
            cur_tid = win32api.GetCurrentThreadId()
            attached = False
            try:
                if fg_tid and fg_tid != cur_tid:
                    win32process.AttachThreadInput(fg_tid, cur_tid, True)
                    attached = True
                win32gui.BringWindowToTop(hwnd)
                win32gui.SetForegroundWindow(hwnd)
            finally:
                if attached:
                    try:
                        win32process.AttachThreadInput(fg_tid, cur_tid, False)
                    except Exception:
                        pass
        except Exception:
            pass

    def click_tk_client_point(self, top_hwnd: int, cx: int, cy: int, fallback_real_mouse: bool = False) -> bool:
        """Click a client point inside a Tkinter window by drilling down to the deepest TkChild.

        Sends WM_MOUSEMOVE first so Tkinter activates hover/Enter state before ButtonPress/Release.
        Optionally falls back to a brief cursor-restoring real mouse click if requested.
        """
        try:
            if fallback_real_mouse:
                old_pos = win32api.GetCursorPos()
                self._bring_to_foreground(top_hwnd)
                time.sleep(0.08)
                sx, sy = win32gui.ClientToScreen(top_hwnd, (int(cx), int(cy)))
                win32api.SetCursorPos((sx, sy))
                time.sleep(0.04)
                log.debug("置顶真实点击 target_screen=(%d, %d) actual_cursor=%s", sx, sy, win32api.GetCursorPos())
                win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
                time.sleep(0.06)
                win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
                time.sleep(0.04)
                try:
                    win32api.SetCursorPos(old_pos)
                except Exception:
                    pass
                return True

            sx, sy = win32gui.ClientToScreen(top_hwnd, (int(cx), int(cy)))
            cur = top_hwnd
            for _ in range(8):
                pt_in_cur = win32gui.ScreenToClient(cur, (sx, sy))
                child = win32gui.ChildWindowFromPointEx(cur, pt_in_cur, win32con.CWP_SKIPINVISIBLE)
                if not child or child == cur:
                    break
                cur = child
            tx, ty = win32gui.ScreenToClient(cur, (sx, sy))
            lparam = win32api.MAKELONG(tx, ty)
            win32gui.PostMessage(cur, win32con.WM_MOUSEMOVE, 0, lparam)
            time.sleep(0.03)
            win32gui.PostMessage(cur, win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, lparam)
            time.sleep(0.06)
            win32gui.PostMessage(cur, win32con.WM_LBUTTONUP, 0, lparam)
            return True
        except Exception as e:
            log.error("点击 BBChannel 窗口失败: %s", e)
            return False

    def _locate_start_button_client_xy(self, main_hwnd: int) -> Tuple[int, int]:
        """Locate BBChannel's circular 开始/停止 button in client coordinates via visual match (with math fallback)."""
        _, _, cw, ch = win32gui.GetClientRect(main_hwnd)
        scale = min(cw / 800.0, ch / 600.0)
        fallback_xy = (cw // 2, int(round(ch - 70.0 * scale)))
        _, xy = self._match_start_stop_button(main_hwnd)
        return xy if xy is not None else fallback_xy

    def click_bbc_start_button(self, main_hwnd: int, bbc_pid: Optional[int] = None) -> bool:
        """Click the circular 开始/停止 button at the bottom-center of BBChannel and verify it took effect."""
        _, _, cw, ch = win32gui.GetClientRect(main_hwnd)
        if cw <= 0 or ch <= 0:
            return False
        if bbc_pid is None:
            try:
                _, bbc_pid = win32process.GetWindowThreadProcessId(main_hwnd)
            except Exception:
                bbc_pid = None
        before, xy = self._match_start_stop_button(main_hwnd)
        if xy is None:
            scale = min(cw / 800.0, ch / 600.0)
            cx, cy = cw // 2, int(round(ch - 70.0 * scale))
        else:
            cx, cy = xy
        log.info("点击 BBChannel 开始/停止 按钮: client=(%d, %d) [size=%dx%d, before_running=%s]", cx, cy, cw, ch, before)
        if before is None:
            # Visual state unavailable -> use reliable foreground cursor-restoring click directly
            return self.click_tk_client_point(main_hwnd, cx, cy, fallback_real_mouse=True)
        ok = self.click_tk_client_point(main_hwnd, cx, cy, fallback_real_mouse=False)
        time.sleep(0.55)
        popup_opened = bool(
            bbc_pid
            and (
                self.find_named_tk_window(bbc_pid, "助战设置及刷本类型确认")
                or self.find_named_tk_window(bbc_pid, "关闭字幕")
            )
        )
        after = self.is_bbc_running(main_hwnd)
        if after == before and not popup_opened:
            log.info("后台 PostMessage 未触发 Tk 按钮，改用置顶瞬时真实点击（自动还原鼠标）...")
            ok = self.click_tk_client_point(main_hwnd, cx, cy, fallback_real_mouse=True)
            time.sleep(0.45)
        return ok

    def confirm_bbc_start_popups(self, bbc_pid: int, wait_s: float = 2.8) -> None:
        """If BBChannel pops up '助战设置及刷本类型确认' or subtitle reminder after Start, confirm it."""
        t0 = time.time()
        while time.time() - t0 < wait_s:
            # 1. Subtitle reminder ("简/繁中服请在游戏中关闭字幕")
            sub_hwnd = self.find_named_tk_window(bbc_pid, "关闭字幕")
            if sub_hwnd:
                _, _, w, h = win32gui.GetClientRect(sub_hwnd)
                log.info("自动确认 BBChannel 字幕提示窗口")
                self.click_tk_client_point(sub_hwnd, int(w * 0.82), int(h * 0.88))
                time.sleep(0.45)
                if win32gui.IsWindow(sub_hwnd) and win32gui.IsWindowVisible(sub_hwnd):
                    self.click_tk_client_point(sub_hwnd, int(w * 0.82), int(h * 0.88), fallback_real_mouse=True)
                    time.sleep(0.4)
                continue

            # 2. AssistReport ("助战设置及刷本类型确认") -> "确认开始" button at bottom-right (proportional for any DPI!)
            rep_hwnd = self.find_named_tk_window(bbc_pid, "助战设置及刷本类型确认")
            if rep_hwnd:
                _, _, w, h = win32gui.GetClientRect(rep_hwnd)
                bx, by = int(w * 0.85), int(h * 0.90)
                log.info("自动点击『助战设置及刷本类型确认』-> 确认开始 client=(%d, %d) [size=%dx%d]", bx, by, w, h)
                self.click_tk_client_point(rep_hwnd, bx, by)
                time.sleep(0.5)
                if win32gui.IsWindow(rep_hwnd) and win32gui.IsWindowVisible(rep_hwnd):
                    self.click_tk_client_point(rep_hwnd, bx, by, fallback_real_mouse=True)
                    time.sleep(0.4)
                return

            time.sleep(0.25)


class BBCSupervisor:
    """Coordinates BBChannel native farming with single-quest AI handoff."""

    def __init__(self, cfg: AppConfig, preempt_stuck_s: float = 12.0) -> None:
        self.cfg = cfg
        self.preempt_stuck_s = preempt_stuck_s
        self.ctrl = BBCWindowController(assets_dir=cfg.assets_dir())
        self.vision = VisionEngine(cfg.assets_dir(), server=cfg.gameplay.server)
        self.ai = FGOAIAgent(cfg.ai)
        self.device: Optional[BaseDevice] = None

        self.enabled = True
        self.interlude_guard = bool(cfg.gameplay.interlude_guard)
        self.in_takeover = False
        self.takeover_count = 0
        self.status_text = "等待 BBChannel 启动..."
        self._stop_all = threading.Event()
        self._abort_takeover = threading.Event()
        self._manual_trigger = threading.Event()
        self._lock = threading.Lock()

        # Pre-error ADB peek state (detects FGO blocked popups before BBC's 180s timeout!)
        self._last_peek_time = 0.0
        self._peek_scene_since: Optional[float] = None
        self._peek_last_frame = None

    def set_enabled(self, val: bool) -> None:
        self.enabled = val
        if not val and self.in_takeover:
            self._abort_takeover.set()
        log.info("AI 协同接管开关已切换为: %s", "开启" if val else "关闭")

    def set_interlude_guard(self, val: bool) -> None:
        self.interlude_guard = bool(val)
        self.cfg.gameplay.interlude_guard = bool(val)
        log.info("幕间防误刷自由本门禁已切换为: %s", "开启" if val else "关闭")

    def trigger_manual_takeover(self) -> None:
        if self.in_takeover:
            log.info("已在 AI 接管中，忽略重复触发。")
            return
        log.info("⚡ 用户手动触发『AI 立即接管本场』！")
        self._manual_trigger.set()

    def shutdown(self) -> None:
        self._stop_all.set()
        self._abort_takeover.set()
        if self.device is not None:
            try:
                self.device.close()
            except Exception:
                pass

    def _ensure_device(self) -> BaseDevice:
        if self.device is None:
            self.device = create_device(self.cfg, dry_run=False)
        return self.device

    def _reset_device(self) -> None:
        """Drop stale MuMu IPC / ADB handle so the next takeover reconnects cleanly (or falls back to ADB)."""
        if self.device is not None:
            try:
                self.device.close()
            except Exception:
                pass
            self.device = None

    def _run_takeover_and_resume(
        self,
        bbc_pid: int,
        main_hwnd: int,
        reason: str,
        need_stop_bbc: bool = False,
        handback_on_next_assist: bool = False,
    ) -> None:
        with self._lock:
            self.in_takeover = True
            self._abort_takeover.clear()
            self._manual_trigger.clear()
        try:
            self.takeover_count += 1
            log.info("================ ⚡ 触发第 %d 次 AI 接管 (%s) ================", self.takeover_count, reason)
            self.status_text = f"AI接管中: {reason}"

            if need_stop_bbc and main_hwnd:
                running_state = self.ctrl.is_bbc_running(main_hwnd)
                if running_state is False:
                    log.info("检测到 BBChannel 当前已处于『停止』状态，无需再点停止按钮。")
                else:
                    log.info("先停止 BBChannel，避免与 AI 争抢模拟器控制权...")
                    self.ctrl.click_bbc_start_button(main_hwnd, bbc_pid=bbc_pid)
                    time.sleep(1.5)
                    for dlg in self.ctrl.find_bbc_dialogs(bbc_pid):
                        self.ctrl.dismiss_dialog(dlg, preference="ok")
                    time.sleep(0.5)

            dev = self._ensure_device()
            runner = InterludeRunner(
                dev,
                self.vision,
                self.ai,
                self.cfg,
                stop_event=self._abort_takeover,
                status_callback=lambda s: setattr(self, "status_text", s),
            )
            outcome = runner.run_single_handoff(
                max_minutes=20.0,
                handback_on_next_assist=handback_on_next_assist,
                interlude_guard=self.interlude_guard,
            )
            log.info("单场 AI 接管结束: outcome=%s", outcome)

            if outcome == "handed_back" and self.enabled and not self._stop_all.is_set():
                self._resume_bbc_native()
            elif outcome == "high_diff_paused":
                self.status_text = "高难多次失败已暂停(看攻略)"
            else:
                self.status_text = "AI接管已停止" if outcome == "stopped" else f"接管结束({outcome})"
        except Exception as e:
            log.exception("AI 接管过程发生异常: %s", e)
            self._reset_device()
            self.status_text = "接管异常(已重置连接)"
        finally:
            self._peek_scene_since = None
            self._peek_last_frame = None
            self._manual_trigger.clear()
            with self._lock:
                self.in_takeover = False

    def _resume_bbc_native(self) -> bool:
        """Click BBChannel's Start button, confirm pre-start popups, and verify BBC actually started."""
        pid2, hwnd2 = self.ctrl.find_bbc_pid_and_main_hwnd()
        if not pid2 or not hwnd2:
            self.status_text = "未找到 BBC 窗口"
            return False
        for dlg in self.ctrl.find_bbc_dialogs(pid2):
            self.ctrl.dismiss_dialog(dlg, preference="ok")
        time.sleep(0.4)
        if self.ctrl.is_bbc_running(hwnd2) is True:
            log.info("检测到 BBChannel 已在运行中，无需重复点击开始。")
            self.status_text = "监护 BBC 机刷中"
            return True

        self.status_text = "交还 BBChannel 继续机刷..."
        started = False
        for attempt in (1, 2, 3):
            log.info("🔄 自动点击 BBChannel「开始」，恢复原版高速机刷！(第 %d/3 次)", attempt)
            self.ctrl.click_bbc_start_button(hwnd2, bbc_pid=pid2)
            self.ctrl.confirm_bbc_start_popups(pid2, wait_s=3.0)
            time.sleep(0.6)
            running_now = self.ctrl.is_bbc_running(hwnd2)
            log.info("BBChannel 启动后状态核验: running=%s", running_now)
            if running_now is True:
                started = True
                break
            if running_now is None and attempt >= 2:
                started = True
                break
        if not started:
            log.warning("⚠️ 连续 3 次尝试启动 BBChannel 后按钮仍显示『开始』，请检查是否被弹窗遮挡或手动点一次开始。")
            self.status_text = "请手动点BBC开始"
            return False
        self.status_text = "监护 BBC 机刷中"
        return True

    def _recover_support_missing_and_resume(
        self, bbc_pid: int, main_hwnd: int, reason: str, need_stop_bbc: bool = True
    ) -> None:
        """Fast 0-Token recovery for FGO's '该支援角色不存在。[退出]' error without crashing BBChannel.

        Stops BBC (if hanging on tips/loading), taps [退出], waits for FGO to return to Assist Select,
        and immediately restarts BBChannel so it picks a fresh valid support!
        """
        with self._lock:
            self.in_takeover = True
            self._abort_takeover.clear()
        fallback_to_ai = False
        try:
            self.takeover_count += 1
            log.warning("================ ⚡ 触发第 %d 次『该助战不存在』0-Token 极速自愈 (%s) ================", self.takeover_count, reason)
            self.status_text = "自愈: 处理『该助战不存在』"

            if need_stop_bbc and main_hwnd:
                running_state = self.ctrl.is_bbc_running(main_hwnd)
                if running_state is not False:
                    log.info("先暂停 BBChannel（避免其干等进图超时挂掉）...")
                    self.ctrl.click_bbc_start_button(main_hwnd)
                    time.sleep(1.2)
                    for dlg in self.ctrl.find_bbc_dialogs(bbc_pid):
                        self.ctrl.dismiss_dialog(dlg, preference="ok")
                    time.sleep(0.4)

            dev = self._ensure_device()
            log.info("点击 FGO『该支援角色不存在』弹窗的『退出』按钮 (0 Token)...")
            dev.touch_rect(BTN_MODAL_EXIT, delay=1.5)

            # Wait up to 18s for FGO to drop cleanly back to Assist Select / Team Confirm
            resumed_screen: Optional[Scene] = None
            deadline = time.time() + 18.0
            while time.time() < deadline and not self._stop_all.is_set() and not self._abort_takeover.is_set():
                scr = dev.snapshot()
                sc, _ = self.vision.detect_scene(scr)
                if sc == Scene.SUPPORT_MISSING:
                    log.info("再次检测到『退出』弹窗 -> 补点『退出』")
                    dev.touch_rect(BTN_MODAL_EXIT, delay=1.5)
                    continue
                if sc == Scene.RECONNECT:
                    log.info("恢复途中检测到断线重连 -> 点击重试")
                    dev.touch_rect(BTN_RECONNECT, delay=1.5)
                    continue
                if sc in (Scene.ASSIST_SELECT, Scene.TEAM_CONFIRM, Scene.RUN_AGAIN):
                    resumed_screen = sc
                    break
                time.sleep(0.7)

            if resumed_screen is not None and self.enabled and not self._stop_all.is_set():
                log.info("✅ 已返回 %s，立刻重启 BBChannel 重选助战继续刷本！(0 Token)", resumed_screen.value)
                self._resume_bbc_native()
            else:
                log.warning("点击『退出』后未直接回到助战界面，转入完整 AI 接管流程兜底。")
                fallback_to_ai = True
        except Exception as e:
            log.exception("『该助战不存在』极速自愈异常: %s", e)
            self.status_text = "自愈异常(看日志)"
        finally:
            self._peek_scene_since = None
            self._peek_last_frame = None
            self._manual_trigger.clear()
            with self._lock:
                self.in_takeover = False

        if fallback_to_ai and self.enabled and not self._stop_all.is_set():
            self._run_takeover_and_resume(bbc_pid, main_hwnd, reason=f"{reason}(兜底)", need_stop_bbc=False)

    def _proactive_fgo_peek(self) -> Optional[str]:
        """Low-frequency read-only ADB check (0 Token) while BBChannel is running.

        Catches:
        1. '该支援角色不存在。[退出]' before BBC hangs for 180s;
        2. '编制限制' / stuck TEAM_CONFIRM / ASSIST_SELECT / LOADING before BBC times out;
        3. When interlude_guard=True: intercepts '连续出击' (RUN_AGAIN) and chapter stage maps
           ('前往幕间物语' / '前往故事的舞台') so BBChannel NEVER wanders into farming Free Quests!
        """
        if self.preempt_stuck_s <= 0 and not self.interlude_guard:
            return None
        now = time.time()
        poll_interval = 1.5 if self.interlude_guard else 4.0
        if now - self._last_peek_time < poll_interval:
            return None
        self._last_peek_time = now
        try:
            dev = self._ensure_device()
            scr = dev.snapshot()
        except Exception:
            self._reset_device()
            return None

        scene, _ = self.vision.detect_scene(scr)
        if scene == Scene.SUPPORT_MISSING:
            return "support_missing:提前检测到『该支援角色不存在』"
        if scene == Scene.FORMATION_RESTRICTED:
            return "提前检测到编制限制"

        # Interlude anti-Free-Quest guard: active continuously while BBChannel runs!
        if self.interlude_guard:
            if scene == Scene.RUN_AGAIN:
                return "interlude_guard:检测到『连续出击』防误刷自由本"
            if scene == Scene.INTERLUDE_GOTO_STAGE:
                return "interlude_guard:检测到幕间总列表(前往故事的舞台)"
            if scene == Scene.INTERLUDE_MENU:
                # Chapter stage map with top-left '前往幕间物语' -> color-check brown Interlude vs green Free Quest (0 Token)!
                if self.vision.match(scr, self.vision.ipath("gotoInterlude.png"), roi=(0, 80, 360, 320), threshold=0.75).found:
                    top_kind = classify_stage_top_quest(scr)
                    if top_kind == "free_quest":
                        return "interlude_guard:章节舞台仅剩绿色『自由关卡』，立刻退回幕间总列表"
                    if top_kind == "interlude":
                        return "interlude_guard:章节舞台检测到棕色『幕间物语』，0-Token 安全点入并交还"
                    return "interlude_guard:检测到章节舞台防误点自由关卡"
                # Interlude master list ('幕间物语'): strictly pick Slot 0 at 0 Token before BBC's whole-screen AP.png jumps to Slot 1!
                if self.vision.find_topmost_interlude_entry(scr) is not None:
                    return "interlude_guard:检测到幕间总列表，0-Token 严格按顺序点选第1个幕间并交还"

        if self.preempt_stuck_s <= 0:
            return None

        # Static-stuck check on blocking screens (also catches direct Interlude list if BBC is in 98-run mode).
        # NOTE: Do NOT watch Scene.LOADING here! Normal FGO Interlude downloads easily take 40~90s on '小贴士',
        # while '该支援角色不存在。[退出]' over '小贴士' is ALREADY caught instantaneously as Scene.SUPPORT_MISSING (0 Token)!
        watch_scenes = (Scene.TEAM_CONFIRM, Scene.ASSIST_SELECT, Scene.UNKNOWN)
        if self.interlude_guard:
            watch_scenes = watch_scenes + (Scene.INTERLUDE_MENU,)

        if scene in watch_scenes:
            if self._peek_scene_since is None:
                self._peek_scene_since = now
                self._peek_last_frame = scr
                return None
            diff = frame_diff_score(self._peek_last_frame, scr) if self._peek_last_frame is not None else 99.0
            self._peek_last_frame = scr
            limit_s = min(self.preempt_stuck_s, 8.0) if scene == Scene.INTERLUDE_MENU else self.preempt_stuck_s
            if diff < 3.5 and (now - self._peek_scene_since) >= limit_s:
                if scene == Scene.INTERLUDE_MENU and self.interlude_guard:
                    return f"interlude_guard:幕间列表静止({int(now - self._peek_scene_since)}s)"
                return f"提前检测到{scene.value}静止卡住({int(now - self._peek_scene_since)}s)"
            if diff >= 3.5:
                self._peek_scene_since = now
        else:
            self._peek_scene_since = None
            self._peek_last_frame = None
        return None

    def monitor_loop(self) -> None:
        log.info("🛡️ BBC + AI 协同监护器已启动，正在监听 BBChannel.exe ...")
        while not self._stop_all.is_set():
            try:
                self._monitor_step()
            except Exception as e:
                log.exception("监护循环发生偶发异常（自动恢复）: %s", e)
                time.sleep(1.0)

    def _monitor_step(self) -> None:
        bbc_pid, main_hwnd = self.ctrl.find_bbc_pid_and_main_hwnd()
        if not bbc_pid or not main_hwnd:
            self.status_text = "等待 BBChannel 启动..."
            time.sleep(1.0)
            return

        if self._manual_trigger.is_set():
            self._manual_trigger.clear()
            self._run_takeover_and_resume(bbc_pid, main_hwnd, reason="手动接管", need_stop_bbc=True)
            return

        if self.ai.tracker.budget_exceeded():
            sym = currency_symbol(self.ai.tracker.currency)
            self.status_text = f"已达预算上限 {sym}{self.cfg.ai.max_budget:g}"
            self.enabled = False
            log.error("⛔ 累计预估费用已达预算上限，自动关闭 AI 接管并暂停！")
            time.sleep(2.0)
            return

        if not self.enabled:
            self.status_text = "AI 接管已关闭"
            time.sleep(0.6)
            return

        self.status_text = "监护 BBC 机刷中"

        # 1. Instant interception of BBChannel MessageBox popups (0.4s latency)
        dialogs = self.ctrl.find_bbc_dialogs(bbc_pid)
        for dlg in dialogs:
            action, btn_pref = classify_bbc_dialog(dlg.title, dlg.body)
            if action == "takeover":
                short_reason = (dlg.title or dlg.body[:18]).replace("\n", " ")
                log.warning("🚨 捕获 BBChannel 异常弹窗: title=%r body=%r", dlg.title, dlg.body[:120])
                self.ctrl.dismiss_dialog(dlg, preference=btn_pref)
                time.sleep(0.8)
                for dlg2 in self.ctrl.find_bbc_dialogs(bbc_pid):
                    self.ctrl.dismiss_dialog(dlg2, preference="ok")
                time.sleep(0.4)
                # Fast 0-Token path if FGO is currently blocked by '该支援角色不存在。[退出]'
                try:
                    cur_scene, _ = self.vision.detect_scene(self._ensure_device().snapshot())
                except Exception:
                    cur_scene = Scene.UNKNOWN
                if cur_scene == Scene.SUPPORT_MISSING or any(k in (dlg.body or "") for k in ("不存在", "支援角色")):
                    self._recover_support_missing_and_resume(
                        bbc_pid, main_hwnd, reason=short_reason, need_stop_bbc=False
                    )
                else:
                    self._run_takeover_and_resume(bbc_pid, main_hwnd, reason=short_reason, need_stop_bbc=False)
                return
            elif action == "intentional_stop":
                self.status_text = "BBC 正常结束/停止"
                if getattr(self, "_last_intentional_dlg_hwnd", None) != dlg.hwnd:
                    self._last_intentional_dlg_hwnd = dlg.hwnd
                    log.info("检测到 BBChannel 正常结束弹窗 (%s): %s，不自动接管。", dlg.title, dlg.body[:80].replace("\n", " "))
                time.sleep(2.0)
                return

        # 2. Proactive pre-timeout peek (ONLY when BBChannel is actively running, not when user stopped it!)
        if self.ctrl.is_bbc_running(main_hwnd) is False:
            self._peek_scene_since = None
            self._peek_last_frame = None
            time.sleep(0.6)
            return

        preempt_reason = self._proactive_fgo_peek()
        if preempt_reason:
            if preempt_reason.startswith("support_missing:"):
                clean_reason = preempt_reason.split(":", 1)[1]
                log.warning("🚨 %s，在 BBC 超时报错前触发 0-Token 极速自愈！", clean_reason)
                self._recover_support_missing_and_resume(
                    bbc_pid, main_hwnd, reason=clean_reason, need_stop_bbc=True
                )
            elif preempt_reason.startswith("interlude_guard:"):
                clean_reason = preempt_reason.split(":", 1)[1]
                log.warning("🛡️ [防误刷自由本] %s -> 立刻暂停 BBC 并安全切回下一幕间助战页再交还！", clean_reason)
                self._run_takeover_and_resume(
                    bbc_pid,
                    main_hwnd,
                    reason=clean_reason,
                    need_stop_bbc=True,
                    handback_on_next_assist=True,
                )
            else:
                log.warning("🚨 %s，在 BBC 超时报错前主动接管！", preempt_reason)
                self._run_takeover_and_resume(bbc_pid, main_hwnd, reason=preempt_reason, need_stop_bbc=True)
            return

        time.sleep(0.45)


class FloatingAIOverlay:
    """Compact floating 'AI' toggle pill docked right onto BBChannel's UI (next to 刷本类型)."""

    def __init__(self, supervisor: BBCSupervisor) -> None:
        self.sup = supervisor
        self.root = tk.Tk()
        self.root.title("BBC AI 协同开关")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.94)
        self.root.configure(bg="#1E222A")

        # User-draggable custom offset relative to BBChannel client top-left
        self._custom_offset: Optional[Tuple[int, int]] = None
        self._drag_start: Optional[Tuple[int, int]] = None

        frame = tk.Frame(self.root, bg="#1E222A", highlightbackground="#F5C542", highlightthickness=2)
        frame.pack(fill="both", expand=True)

        top_row = tk.Frame(frame, bg="#1E222A")
        top_row.pack(fill="x", padx=6, pady=(4, 2))

        self.toggle_btn = tk.Button(
            top_row,
            text="AI接管: 开",
            font=("Microsoft YaHei UI", 9, "bold"),
            fg="#FFFFFF",
            bg="#1E9E5A",
            activebackground="#178249",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
            command=self._on_toggle,
        )
        self.toggle_btn.pack(side="left")

        self.now_btn = tk.Button(
            top_row,
            text="接管本场",
            font=("Microsoft YaHei UI", 9),
            fg="#1E222A",
            bg="#F5C542",
            activebackground="#E0B030",
            relief="flat",
            padx=6,
            pady=2,
            cursor="hand2",
            command=self.sup.trigger_manual_takeover,
        )
        self.now_btn.pack(side="left", padx=(4, 0))

        self.guard_btn = tk.Button(
            top_row,
            text="防自由本: 开",
            font=("Microsoft YaHei UI", 8, "bold"),
            fg="#FFFFFF",
            bg="#2E86C1",
            activebackground="#21618C",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=5,
            pady=2,
            cursor="hand2",
            command=self._on_toggle_guard,
        )
        self.guard_btn.pack(side="left", padx=(4, 0))

        close_btn = tk.Button(
            top_row,
            text="×",
            font=("Microsoft YaHei UI", 9, "bold"),
            fg="#AAAAAA",
            bg="#1E222A",
            activebackground="#C0392B",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=4,
            cursor="hand2",
            command=self._on_close,
        )
        close_btn.pack(side="right", padx=(4, 0))

        self.status_lbl = tk.Label(
            frame,
            text="等待 BBChannel 启动...",
            font=("Microsoft YaHei UI", 8),
            fg="#D8DEE9",
            bg="#1E222A",
            anchor="w",
        )
        self.status_lbl.pack(fill="x", padx=6, pady=(0, 4))

        # Allow dragging by the status bar or frame
        for w in (frame, self.status_lbl):
            w.bind("<ButtonPress-1>", self._start_drag)
            w.bind("<B1-Motion>", self._do_drag)

        self._hidden = False
        self.root.after(200, self._refresh_ui)

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_start = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _do_drag(self, event: tk.Event) -> None:
        if self._drag_start is None:
            return
        nx = event.x_root - self._drag_start[0]
        ny = event.y_root - self._drag_start[1]
        self.root.geometry(f"+{nx}+{ny}")
        _, main_hwnd = self.sup.ctrl.find_bbc_pid_and_main_hwnd()
        if main_hwnd:
            cx, cy = win32gui.ClientToScreen(main_hwnd, (0, 0))
            self._custom_offset = (nx - cx, ny - cy)

    def _on_toggle(self) -> None:
        self.sup.set_enabled(not self.sup.enabled)

    def _on_toggle_guard(self) -> None:
        self.sup.set_interlude_guard(not self.sup.interlude_guard)

    def _on_close(self) -> None:
        self.sup.shutdown()
        self.root.destroy()

    def _refresh_ui(self) -> None:
        if self.sup._stop_all.is_set():
            self.root.destroy()
            return

        # Update toggle & status text
        if self.sup.in_takeover:
            self.toggle_btn.configure(text="AI接管中...", bg="#E67E22")
        elif self.sup.enabled:
            self.toggle_btn.configure(text="AI接管: 开", bg="#1E9E5A")
        else:
            self.toggle_btn.configure(text="AI接管: 关", bg="#5C6370")

        if self.sup.interlude_guard:
            self.guard_btn.configure(text="防自由本: 开", bg="#2E86C1")
        else:
            self.guard_btn.configure(text="防自由本: 关", bg="#5C6370")

        tr = self.sup.ai.tracker
        sym = currency_symbol(tr.currency)
        cost_part = f" | AI:{tr.session.calls}次 {sym}{tr.session.estimated_cost:.4f}"
        self.status_lbl.configure(text=self.sup.status_text[:18] + cost_part)

        # Track BBChannel window position (dock right next to "刷本类型" dropdown!)
        _, main_hwnd = self.sup.ctrl.find_bbc_pid_and_main_hwnd()
        if main_hwnd and win32gui.IsWindowVisible(main_hwnd) and not win32gui.IsIconic(main_hwnd):
            if self._hidden:
                self.root.deiconify()
                self._hidden = False
            _, _, cw, ch = win32gui.GetClientRect(main_hwnd)
            sx, sy = win32gui.ClientToScreen(main_hwnd, (0, 0))
            if self._custom_offset is not None:
                px, py = sx + self._custom_offset[0], sy + self._custom_offset[1]
            else:
                # Default dock spot: right beside the "刷本类型" combobox!
                px = sx + int(cw * 0.59)
                py = sy + int(ch * 0.44)
            self.root.geometry(f"+{px}+{py}")
        else:
            # Keep floating at top-right if BBC not yet launched; hide only if BBC is minimized
            if main_hwnd and win32gui.IsIconic(main_hwnd):
                if not self._hidden:
                    self.root.withdraw()
                    self._hidden = True
            elif self._hidden:
                self.root.deiconify()
                self._hidden = False

        self.root.after(250, self._refresh_ui)

    def run(self) -> None:
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BBChannel + AI 协同监护器（BBC机刷 + 异常AI单场接管）")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="配置文件路径")
    p.add_argument("--no-ui", action="store_true", help="无悬浮按钮，仅命令行后台监护")
    p.add_argument("--preempt-seconds", type=float, default=16.0, help="提前预判卡住秒数（0=仅响应BBC弹窗，不提前ADB探测）")
    p.add_argument("-v", "--verbose", action="store_true", help="详细日志")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    log_dir = APP_DIR / "debug_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    live_log = log_dir / "supervisor_live.log"
    handlers: List[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(live_log, mode="a", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        save_default_config(cfg_path)
    cfg = load_config(cfg_path)

    sup = BBCSupervisor(cfg, preempt_stuck_s=args.preempt_seconds)
    worker = threading.Thread(target=sup.monitor_loop, name="bbc-monitor", daemon=True)
    worker.start()

    try:
        if args.no_ui:
            while worker.is_alive():
                time.sleep(0.5)
        else:
            overlay = FloatingAIOverlay(sup)
            overlay.run()
    except KeyboardInterrupt:
        log.info("收到 Ctrl+C，退出协同监护器。")
    finally:
        sup.shutdown()
        if sup.ai.tracker.session.calls > 0:
            print("\n" + sup.ai.format_usage_summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
