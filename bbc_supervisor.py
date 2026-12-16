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
    analyze_team_slots,
    classify_stage_top_quest,
    frame_diff_score,
    imread_unicode,
)

log = logging.getLogger("fgo_ai.supervisor")

BBC_PROC_NAMES = {"bbchannel.exe", "bbchannel_debug.exe"}

# 幕间守卫触发后，只有「真的看到了自由关卡」才值得去停 BBC。
#
# 停 BBC 的代价很高：Tk 按钮只认真实鼠标点击，必须抢一次前台焦点；而且 18:16~18:28 的
# 日志证明这类停 BBC 的尝试全部失败（『停不下 BBChannel（按钮不可点）』×4），结果只是
# 白白打断连刷。所以正常幕间流程（棕色『幕间物语』、幕间总列表、『前往故事的舞台』、
# 『连续出击』）一律不停 BBC，只做 0-Token 点击，交还时 BBC 若仍在跑就什么都不点。
INTERLUDE_GUARD_STOP_BBC_MARKERS = (
    "仅剩绿色『自由关卡』",
    "防误点自由关卡",
    "强化任务",
    "每日任务",
    "迦勒底之门",
    "连续出击",
)


def interlude_guard_needs_stop(reason: str) -> bool:
    """True only when the guard really saw a Free Quest that BBC might waste AP on."""
    return any(m in (reason or "") for m in INTERLUDE_GUARD_STOP_BBC_MARKERS)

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

    # 『队伍配置错误』body 原文: "点击确定继续，若需要修改队伍请点击取消后自行游戏中修改"。
    # 旧逻辑选『取消』-> BBC 停下 -> AI 接管（跳过从者校验）打完一场 -> 交还 BBC ->
    # BBC 再校验队伍 -> 又不符 -> 又停下。17:23~17:48 那 25 分钟的死循环就是这么来的。
    # 现在选『确定』: BBC 立刻用场上现有队伍继续刷, 连刷不断。队伍真实不一致只在日志里告警。
    # 标题只是第一道门。BBC 这张弹窗的 body 固定写成:
    #   队伍和游戏中不符(部分从者可能识别不准请自行确认)！是否继续？
    #   点击确定继续，若需要修改队伍请点击取消后自行游戏中修改。
    # 只要 body 命中这组措辞，就一律『确定继续』——否则一旦 BBC 改了标题(变成『配置错误』
    # 『警告』之类)，旧逻辑会落进 takeover → 点『取消』→ BBC 按弹窗约定停掉脚本，
    # 用户看到的就是「明明能刷，被 AI 掐了」。
    if "队伍配置错误" in t:
        return "continue", "ok"
    if ("队伍和游戏中不符" in b) or ("队伍配置" in b and "是否继续" in b) or ("点击确定继续" in b):
        return "continue", "ok"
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
        # (x, y, size) of the last matched 开始/停止 button in captured-frame coordinates.
        # Lets is_bbc_running() re-score a tiny patch (~2ms) instead of sweeping the whole window.
        self._btn_cache: Optional[Tuple[int, int, int]] = None
        # Set by click_bbc_start_button() when it refused to click because the user was busy /
        # fullscreen was up: the caller must DEFER, not retry in a tight loop.
        self._last_click_deferred: Optional[str] = None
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

    # Minimum NCC score for a trustworthy 开始/停止 match. Measured on a live window:
    # running -> stop≈0.85 / start≈0.71 ; stopped -> start≈0.85 / stop≈0.71.
    _BTN_SCORE_MIN = 0.58

    def _score_btn_at(
        self, gray: np.ndarray, core: np.ndarray, x: int, y: int, sz: int, pad: int = 20
    ) -> Tuple[float, Tuple[int, int]]:
        """Score one template in a small window around a cached position (fast path, ~2ms)."""
        y1, x1 = max(0, y - pad), max(0, x - pad)
        y2, x2 = min(gray.shape[0], y + sz + pad), min(gray.shape[1], x + sz + pad)
        sub = gray[y1:y2, x1:x2]
        if sub.shape[0] < sz or sub.shape[1] < sz:
            return -1.0, (x, y)
        r = cv2.matchTemplate(sub, cv2.resize(core, (sz, sz)), cv2.TM_CCOEFF_NORMED)
        _, v, _, l = cv2.minMaxLoc(r)
        return float(v), (x1 + int(l[0]), y1 + int(l[1]))

    def _to_client_xy(
        self, main_hwnd: int, loc: Tuple[int, int], sz: int, y_off: int
    ) -> Tuple[int, int]:
        wl, wt, _, _ = win32gui.GetWindowRect(main_hwnd)
        return win32gui.ScreenToClient(
            main_hwnd, (wl + loc[0] + sz // 2, wt + y_off + loc[1] + sz // 2)
        )

    def _match_start_stop_button(self, main_hwnd: int) -> Tuple[Optional[bool], Optional[Tuple[int, int]]]:
        """Multi-scale opaque-center match for BBChannel's circular 开始/停止 button.

        Returns (is_running, client_xy) where is_running is True='停止', False='开始', or None.
        Cropping [30:124, 30:124] avoids transparent corner bleed on the 154x154 RGBA icons.

        IMPORTANT: BBChannel's Tk canvas keeps a FIXED logical layout — when the user resizes
        the window, the extra area stays blank white and the button does NOT follow any window
        ratio. The old fixed ROI (bottom 30%, x 35%~65%) therefore missed the button on every
        window that was not the default size, making every state query return None. That None
        then triggered a blind real-mouse click, which could land on empty canvas OR toggle a
        freshly started BBC back to 停止 and make BBC throw an error.
        So: search the whole lower frame and require the start/stop pair to agree on position.

        A hit caches the button rectangle, so subsequent polls cost ~2ms instead of a full
        multi-scale sweep; the cache self-heals (full re-scan) when the window moves/resizes.
        """
        if self._start_tmpl is None or self._stop_tmpl is None:
            return None, None
        bgr = self.capture_window_bgr(main_hwnd)
        if bgr is None:
            return None, None
        wh, ww = bgr.shape[:2]
        y0 = int(wh * 0.30)
        roi = bgr[y0:wh, :]
        if roi.size == 0:
            return None, None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Crop opaque center square containing the bold '开始'/'停止' glyph
        sh, sw = self._start_tmpl.shape[:2]
        m = int(min(sh, sw) * 0.19)
        st_core = self._start_tmpl[m:sh - m, m:sw - m]
        sp_core = self._stop_tmpl[m:sh - m, m:sw - m]

        # --- Fast path: re-score the cached rectangle only ---
        if self._btn_cache is not None:
            gx, gy, csz = self._btn_cache
            lx, ly = gx, gy - y0
            if 0 <= ly and 0 <= lx and ly + csz <= gray.shape[0] and lx + csz <= gray.shape[1]:
                vs, ls = self._score_btn_at(gray, st_core, lx, ly, csz)
                vp, lp = self._score_btn_at(gray, sp_core, lx, ly, csz)
                if max(vs, vp) >= self._BTN_SCORE_MIN:
                    running = vp >= vs
                    v, loc = (vp, lp) if running else (vs, ls)
                    self._btn_cache = (loc[0], loc[1] + y0, csz)
                    log.debug("BBC 按钮(缓存): start=%.3f stop=%.3f -> running=%s", vs, vp, running)
                    return running, self._to_client_xy(main_hwnd, loc, csz, y0)
            log.debug("按钮位置缓存失效，重新全图搜索")
            self._btn_cache = None

        # --- Slow path: full sweep over the lower frame ---
        # start/stop are the SAME circular button differing only in the centre glyph, so at the
        # button's real location one of them wins by a margin. The old code took each template's
        # GLOBAL maximum independently and then compared their locations — on the current BBC
        # build those two maxima land ~270px apart (start peaks on a small-scale false positive,
        # stop peaks on the real button), which tripped the 'start/stop 指向不同位置' refusal and
        # made EVERY state query return None -> the supervisor could never resume BBC. Fix: match
        # the two templates JOINTLY (per-pixel max) so the winner is decided at one real location.
        best_joint = -1.0
        best_loc = (0, 0)
        best_sz = 0
        running = False
        for sz in (55, 68, 82, 96, 112, 130, 150, 170):
            if gray.shape[0] < sz or gray.shape[1] < sz:
                continue
            r_st = cv2.matchTemplate(gray, cv2.resize(st_core, (sz, sz)), cv2.TM_CCOEFF_NORMED)
            r_sp = cv2.matchTemplate(gray, cv2.resize(sp_core, (sz, sz)), cv2.TM_CCOEFF_NORMED)
            _, v, _, l = cv2.minMaxLoc(np.maximum(r_st, r_sp))
            if float(v) > best_joint:
                best_joint = float(v)
                best_loc = (int(l[0]), int(l[1]))
                best_sz = sz
                running = float(r_sp[l[1], l[0]]) >= float(r_st[l[1], l[0]])
                log.debug(
                    "BBC 按钮候选: sz=%d joint=%.3f start=%.3f stop=%.3f @%s -> running=%s",
                    sz, best_joint, float(r_st[l[1], l[0]]), float(r_sp[l[1], l[0]]), best_loc, running,
                )
        log.debug("BBC 按钮状态检测: joint=%.3f @%s (sz=%d) -> running=%s", best_joint, best_loc, best_sz, running)
        if best_joint < self._BTN_SCORE_MIN:
            return None, None
        self._btn_cache = (best_loc[0], best_loc[1] + y0, best_sz)
        return running, self._to_client_xy(main_hwnd, best_loc, best_sz, y0)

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

    @staticmethod
    def is_screen_locked() -> bool:
        """True when the Winlogon/lock screen owns the input desktop.

        While locked, every simulated mouse event (SetCursorPos / mouse_event / SendInput) goes to
        the secure desktop and never reaches BBChannel. PostMessage does reach the window, but Tk
        rebuilds the modifier state from GetKeyState() and therefore drops a synthesized click
        (verified on a live window: not even the pressed bitmap changes). So there is no way to
        press BBC's Tk button while the screen is locked — callers must defer instead.
        """
        try:
            u = ctypes.windll.user32
            hdesk = u.OpenInputDesktop(0, False, 0x0100)  # DESKTOP_READOBJECTS
            if not hdesk:
                return True
            try:
                buf = ctypes.create_unicode_buffer(256)
                needed = ctypes.c_ulong(0)
                ok = u.GetUserObjectInformationW(hdesk, 2, buf, 512, ctypes.byref(needed))  # UOI_NAME
                return bool(ok) and buf.value.strip().lower() != "default"
            finally:
                u.CloseDesktop(hdesk)
        except Exception:
            return False

    @staticmethod
    def user_idle_seconds() -> float:
        """Seconds since the last real keyboard/mouse input (used to avoid stealing the cursor)."""
        class LASTINPUTINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

        try:
            li = LASTINPUTINFO()
            li.cbSize = ctypes.sizeof(LASTINPUTINFO)
            if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(li)):
                return 999.0
            return max(0.0, (ctypes.windll.kernel32.GetTickCount() - li.dwTime) / 1000.0)
        except Exception:
            return 999.0

    @staticmethod
    def foreground_fullscreen() -> Optional[str]:
        """Return a label when a real fullscreen window owns the foreground, else None.

        Games, video players and slide shows lose fullscreen (or minimise) the moment another
        window takes the foreground, so a start-click must never happen then. Explorer's shell
        windows are excluded — they cover the screen legitimately.
        """
        try:
            fg = win32gui.GetForegroundWindow()
            if not fg or not win32gui.IsWindowVisible(fg) or win32gui.IsIconic(fg):
                return None
            cls = win32gui.GetClassName(fg) or ""
            if cls in (
                "Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd",
                "MultitaskingViewFrame", "ForegroundStaging", "Windows.UI.Core.CoreWindow",
            ):
                return None
            hmon = win32api.MonitorFromWindow(fg, win32con.MONITOR_DEFAULTTONEAREST)
            ml, mt, mr, mb = win32api.GetMonitorInfo(hmon)["Monitor"]
            wl, wt, wr, wb = win32gui.GetWindowRect(fg)
            if wl <= ml and wt <= mt and wr >= mr and wb >= mb:
                return win32gui.GetWindowText(fg) or cls or "全屏窗口"
        except Exception:
            pass
        return None

    @staticmethod
    def click_gate(min_idle: float = 2.0, fullscreen_idle: float = 120.0) -> Tuple[bool, str]:
        """Decide whether a real mouse click may run RIGHT NOW without disturbing the user.

        There is no way to press BBC's Tk button without activating its window: Tk answers
        WM_MOUSEACTIVATE with MA_ACTIVATE and a posted click is discarded (Tk re-reads the real
        key state). So the only controllable parts are WHEN to click and whether the previous
        foreground window / cursor position get restored afterwards. That makes this gate
        deliberately conservative: a missed click costs a few seconds of idle farming, an
        intrusive click costs the user their typing or their fullscreen game.

        fullscreen_idle: a fullscreen window with no input for this long is treated as
        unattended (video left playing) rather than as active use.
        """
        if BBCWindowController.is_screen_locked():
            return False, "锁屏"
        fs = BBCWindowController.foreground_fullscreen()
        idle = BBCWindowController.user_idle_seconds()
        if fs and idle < fullscreen_idle:
            return False, f"前台全屏({fs})"
        if idle < min_idle:
            return False, f"你在操作(空闲{idle:.1f}s)"
        return True, f"空闲{idle:.0f}s"

    def click_tk_client_point(self, top_hwnd: int, cx: int, cy: int, fallback_real_mouse: bool = False) -> bool:
        """Click a client point inside a Tkinter window by drilling down to the deepest TkChild.

        Sends WM_MOUSEMOVE first so Tkinter activates hover/Enter state before ButtonPress/Release.
        Optionally falls back to a brief cursor-restoring real mouse click if requested.
        """
        try:
            if fallback_real_mouse:
                old_pos = win32api.GetCursorPos()
                prev_fg = win32gui.GetForegroundWindow()
                self._bring_to_foreground(top_hwnd)
                time.sleep(0.06)
                # SAFETY: a real click lands on whatever window is topmost at that screen point.
                # If BBChannel could not be raised (lock screen, foreground lock, user switching
                # windows) the click would hit the user's own window — that is how a resume spam
                # turned into 144 clicks on whatever was in front. Refuse instead of guessing.
                if win32gui.GetForegroundWindow() != top_hwnd:
                    log.warning(
                        "BBC 未能置于前台（当前前台=0x%X），放弃本次真实点击，避免点到你正在用的窗口上。",
                        win32gui.GetForegroundWindow(),
                    )
                    try:
                        win32api.SetCursorPos(old_pos)
                    except Exception:
                        pass
                    return False
                sx, sy = win32gui.ClientToScreen(top_hwnd, (int(cx), int(cy)))
                win32api.SetCursorPos((sx, sy))
                time.sleep(0.03)
                log.debug("置顶真实点击 target_screen=(%d, %d) actual_cursor=%s", sx, sy, win32api.GetCursorPos())
                win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
                time.sleep(0.04)
                win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
                time.sleep(0.03)
                # Hand the foreground back: without this the user's window stays buried behind
                # BBC after every resume and they have to click back into it manually.
                try:
                    if (
                        prev_fg
                        and prev_fg != top_hwnd
                        and win32gui.IsWindow(prev_fg)
                        and win32gui.GetForegroundWindow() == top_hwnd
                    ):
                        self._bring_to_foreground(prev_fg)
                        log.info("已把前台焦点还给原窗口（0x%X），你可以继续在原窗口里操作。", prev_fg)
                except Exception:
                    pass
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

    def _locate_start_button_client_xy(self, main_hwnd: int) -> Optional[Tuple[int, int]]:
        """Locate BBChannel's circular 开始/停止 button in client coordinates via visual match.

        Returns None when the button cannot be identified — callers must NOT fall back to a
        guessed ratio point, because a blind click can hit a running BBC and stop it.
        """
        _, xy = self._match_start_stop_button(main_hwnd)
        return xy

    def _popup_after_start(self, bbc_pid: Optional[int]) -> bool:
        if not bbc_pid:
            return False
        return bool(
            self.find_named_tk_window(bbc_pid, "助战设置及刷本类型确认")
            or self.find_named_tk_window(bbc_pid, "关闭字幕")
        )

    def _wait_bbc_state(
        self, main_hwnd: int, bbc_pid: Optional[int], want: bool, timeout: float = 6.0
    ) -> bool:
        """Poll until the circular button reaches `want` (True=停止/running, False=开始/stopped).

        For want=True a start-time popup also counts as success: BBC opens 『助战设置及刷本类型
        确认』/字幕提示 before the button finishes flipping to 『停止』.
        """
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.is_bbc_running(main_hwnd) is want:
                log.info("✅ BBChannel 状态已切换为 running=%s（用时 %.1fs）", want, time.time() - t0)
                return True
            if want and self._popup_after_start(bbc_pid):
                log.info("✅ BBChannel 已弹出启动确认窗口，视为已接受点击（用时 %.1fs）", time.time() - t0)
                return True
            # A Win32 MessageBox is ALSO proof that BBC accepted the click: it ran, hit its own
            # check (e.g. 『队伍配置错误！』) and is now waiting for a button press. The button
            # stays on 『开始』 the whole time, so without this branch every successful click
            # looked like a failure and got retried forever (17:23~17:48 incident).
            if want and bbc_pid:
                pend = self.find_bbc_dialogs(bbc_pid)
                if pend:
                    log.info(
                        "✅ BBChannel 已响应『开始』并弹出确认窗口 %r，视为点击已被接受（用时 %.1fs）",
                        pend[0].title, time.time() - t0,
                    )
                    return True
            # When STOPPING BBC (want=False), clicking '停止' makes BBC raise a modal '脚本停止！'
            # ('用户退出') MessageBox. While that dialog stays open, the circular button remains
            # stuck on '停止' (running=True) — dismissing it here lets BBC finish stopping cleanly
            # instead of timing out as '按钮不可点' and fooling _monitor_step into thinking the user stopped it!
            if not want and bbc_pid:
                for sdlg in self.find_bbc_dialogs(bbc_pid):
                    if any(k in (sdlg.title + sdlg.body) for k in ("脚本停止", "任务结束", "用户退出")):
                        log.info(
                            "✅ BBChannel 已响应『停止』并弹出 %r，自动点『OK/确定』完成停止（用时 %.1fs）",
                            sdlg.title, time.time() - t0,
                        )
                        self.dismiss_dialog(sdlg, preference="ok")
                        time.sleep(0.45)
                        if self.is_bbc_running(main_hwnd) is not True:
                            return True
            time.sleep(0.35)
        return False

    def click_bbc_start_button(
        self,
        main_hwnd: int,
        bbc_pid: Optional[int] = None,
        want_running: bool = True,
        allow_real_mouse: bool = True,
    ) -> bool:
        """Toggle BBChannel's 开始/停止 button once, then VERIFY the new state.

        Safety rules (learned from the double-click incident):
          1. Never click when the current state is unknown — a blind click is exactly what
             stopped a freshly started BBC and made BBC raise an error.
          2. Never click twice just because verification was slow: if it already runs, return.
          3. Prefer a background PostMessage click (no cursor movement, no foreground switch,
             works while the screen is locked or the user is working elsewhere).
          4. Only fall back to a real mouse click when the background click provably did nothing
             AND the button still reads 『开始』.

        Returns True if the desired state (want_running) is reached.
        """
        _, _, cw, ch = win32gui.GetClientRect(main_hwnd)
        if cw <= 0 or ch <= 0:
            return False
        if bbc_pid is None:
            try:
                _, bbc_pid = win32process.GetWindowThreadProcessId(main_hwnd)
            except Exception:
                bbc_pid = None

        before, xy = self._match_start_stop_button(main_hwnd)
        if before is want_running:
            log.info("BBChannel 按钮已处于目标状态（running=%s），无需点击。", before)
            return True
        if before is None or xy is None:
            log.warning(
                "⚠️ 无法识别 BBChannel 按钮状态，为避免把正在运行的 BBC 点成『停止』，本次放弃点击"
                "（请检查 BBC 窗口是否被遮挡/最小化）。"
            )
            return False

        cx, cy = xy
        self._last_click_deferred = None
        # Lock screen swallows every simulated mouse event (GetCursorPos/mouse_event raise
        # 'Access denied'), and a posted click is dropped by Tk. Nothing can be done here.
        if self.is_screen_locked():
            self._last_click_deferred = "锁屏"
            log.warning("屏幕已锁定：锁屏会吞掉模拟鼠标，BBC 按钮此刻点不了（状态已确认为 running=%s）。", before)
            return False
        log.info(
            "点击 BBC 开始/停止 按钮: client=(%d, %d) [size=%dx%d, before_running=%s, want=%s]",
            cx, cy, cw, ch, before, want_running,
        )

        # 1) Background click first: it is free and harmless. On Tk it usually does nothing
        #    (Tk re-reads the real key state and drops synthesized clicks), but on some builds
        #    / widgets it still lands, so try once and verify.
        self.click_tk_client_point(main_hwnd, cx, cy, fallback_real_mouse=False)
        if self._wait_bbc_state(main_hwnd, bbc_pid, want=want_running, timeout=2.5):
            return True

        # 2) Real cursor fallback. This unavoidably activates BBC's window, so it is gated:
        #    never while the user is typing, never over someone's fullscreen game/video.
        state_now = self.is_bbc_running(main_hwnd)
        if state_now is want_running:
            return True
        # When STARTING BBC (want_running=True), a dialog appearing after the click means the click
        # landed; another click would land ON the dialog.
        # When STOPPING BBC (want_running=False), a blocking MessageBox (e.g. '队伍配置错误！') means
        # BBC is STILL running and modal-blocked — press OK on the dialog first so BBC's main window
        # unblocks and can actually be stopped!
        if bbc_pid:
            blocking_dlgs = self.find_bbc_dialogs(bbc_pid)
            if blocking_dlgs:
                if want_running:
                    log.info("✅ 点击后 BBChannel 弹出确认窗口，视为点击已被接受，不再补点。")
                    return True
                for bdlg in blocking_dlgs:
                    log.info("停止 BBC 前先点『OK/确定』关闭阻塞弹窗 %r，解除主窗口锁定...", bdlg.title)
                    self.dismiss_dialog(bdlg, preference="ok")
                time.sleep(0.45)
                if self.is_bbc_running(main_hwnd) is False:
                    log.info("✅ 关闭弹窗后 BBChannel 已处于停止状态。")
                    return True
        if not allow_real_mouse:
            log.warning("后台点击未生效，且已禁用真实鼠标兜底，本次放弃。")
            return False
        if state_now is None:
            log.warning("后台点击后状态仍无法识别，放弃真实鼠标点击以避免误操作。")
            return False
        ok_gate, why = self.click_gate(min_idle=2.0 if want_running else 1.0)
        if not ok_gate:
            self._last_click_deferred = why
            log.info("⏸️ 现在不适合抢焦点（%s），本次不点击，等条件合适再继续。", why)
            return False
        log.info("后台点击未生效，降级为置顶瞬时真实点击（点击后自动还原鼠标位置与前台窗口）...")
        if not self.click_tk_client_point(main_hwnd, cx, cy, fallback_real_mouse=True):
            self._last_click_deferred = "BBC 无法置顶"
            log.info("⏸️ BBC 置不到前台（锁屏/前台锁），本次不点，等条件合适再交还。")
            return False
        return self._wait_bbc_state(main_hwnd, bbc_pid, want=want_running, timeout=6.0)

    def confirm_bbc_start_popups(self, bbc_pid: int, wait_s: float = 2.8) -> None:
        """If BBChannel pops up '助战设置及刷本类型确认' or subtitle reminder after Start, confirm it."""
        if self.is_screen_locked():
            log.warning("屏幕已锁定：BBC 启动弹窗（助战设置/字幕提示）无法在锁屏下确认，留待解锁后处理。")
            return
        t0 = time.time()
        while time.time() - t0 < wait_s:
            # 0. Win32 MessageBox that BBC raised right after Start (e.g. 『队伍配置错误！』).
            #    These sit in front of the main window and keep the button on 『开始』, so they
            #    must be answered here — otherwise the click is judged "failed" and retried.
            for dlg in self.find_bbc_dialogs(bbc_pid):
                log.info("自动确认 BBChannel 启动弹窗 %r -> 『确定』", dlg.title)
                self.dismiss_dialog(dlg, preference="ok")
                time.sleep(0.5)
                break

            # 1. Subtitle reminder ("简/中服请在游戏中关闭字幕")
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
        self.auto_build_restricted_team = bool(cfg.gameplay.auto_build_restricted_team)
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
        # Timestamp of last no-stop handback at ASSIST_SELECT: uses a shorter (~5s) stuck threshold
        # so if BBChannel's internal loop was out of sync with ASSIST_SELECT, we rescue quickly.
        self._post_handback_assist_at: float = 0.0

        # Deferred start: set when BBC could not be started because the screen was locked or the
        # user was actively typing. monitor_loop retries once the desktop is usable again.
        self._pending_resume = False
        self._pending_tries = 0
        self._pending_next_at = 0.0
        # Owed-resume bookkeeping. The old limit was "60 tries", which at ~48s per try meant
        # 48 minutes of pointless clicking. Time is what matters, and the clock only starts
        # once a click is actually possible (never while the screen is locked).
        self._pending_first_try_at = 0.0
        self._pending_max_s = 600.0

    def set_enabled(self, val: bool) -> None:
        self.enabled = val
        if not val and self.in_takeover:
            self._abort_takeover.set()
        log.info("AI 协同接管开关已切换为: %s", "开启" if val else "关闭")

    def set_interlude_guard(self, val: bool) -> None:
        self.interlude_guard = bool(val)
        self.cfg.gameplay.interlude_guard = bool(val)
        log.info("幕间防误刷自由本门禁已切换为: %s", "开启" if val else "关闭")

    def set_auto_build_restricted_team(self, val: bool) -> None:
        self.auto_build_restricted_team = bool(val)
        self.cfg.gameplay.auto_build_restricted_team = bool(val)
        log.info("编制限制自动肖像建队开关已切换为: %s", "开启" if val else "关闭")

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
        aborted_on_stop = False
        try:
            self.takeover_count += 1
            log.info("================ ⚡ 触发第 %d 次 AI 接管 (%s) ================", self.takeover_count, reason)
            self.status_text = f"AI接管中: {reason}"

            if need_stop_bbc and main_hwnd:
                # Dismiss any modal BBC popup (e.g. '队伍配置错误！') with OK first so the main window
                # is not modal-locked when we press BBChannel's Stop button.
                for pre_dlg in self.ctrl.find_bbc_dialogs(bbc_pid):
                    log.info("停止 BBC 前先点『OK/确定』关闭弹窗 %r...", pre_dlg.title)
                    self.ctrl.dismiss_dialog(pre_dlg, preference="ok")
                    time.sleep(0.4)
                running_state = self.ctrl.is_bbc_running(main_hwnd)
                if running_state is False:
                    log.info("检测到 BBChannel 当前已处于『停止』状态，无需再点停止按钮。")
                else:
                    log.info("先停止 BBChannel，避免与 AI 争抢模拟器控制权...")
                    stopped = self.ctrl.click_bbc_start_button(
                        main_hwnd, bbc_pid=bbc_pid, want_running=False
                    )
                    if not stopped:
                        # Re-check if BBC already popped its own '脚本停止！' confirmation dialog;
                        # dismissing it unblocks the button so we don't wrongly abort as '按钮不可点'!
                        for post_dlg in self.ctrl.find_bbc_dialogs(bbc_pid):
                            if any(k in (post_dlg.title + post_dlg.body) for k in ("脚本停止", "任务结束", "用户退出")):
                                log.info("检测到停止确认弹窗 %r -> 自动点『OK/确定』后复核 BBC 状态", post_dlg.title)
                                self.ctrl.dismiss_dialog(post_dlg, preference="ok")
                                time.sleep(0.45)
                        if self.ctrl.is_bbc_running(main_hwnd) is False:
                            stopped = True
                    if not stopped and self.ctrl.is_bbc_running(main_hwnd) is True:
                        why_now = getattr(self.ctrl, "_last_click_deferred", None) or "按钮不可点"
                        # Happens on the lock screen, while the user is typing, or over a
                        # fullscreen game: the button cannot be pressed without disturbing them.
                        # Taking over anyway would make BBC and the AI fight over the emulator.
                        # Keep _peek_scene_since intact (aborted_on_stop=True) so we retry in ~1.5s
                        # as soon as the cursor pauses instead of waiting another 17s!
                        aborted_on_stop = True
                        log.warning(
                            "⚠️ 停不下 BBChannel（%s）。为避免和 BBC 抢控制权，"
                            "本次接管暂缓，约 1.5s 后（鼠标停稳时）自动重试。", why_now
                        )
                        self.status_text = f"待接管BBC({why_now})"
                        return
                    time.sleep(1.0)
                    for dlg in self.ctrl.find_bbc_dialogs(bbc_pid):
                        self.ctrl.dismiss_dialog(dlg, preference="ok")
                    time.sleep(0.4)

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
                if not need_stop_bbc and handback_on_next_assist:
                    # We left BBC running while jumping FGO to ASSIST_SELECT; watch closely for ~5s
                    # in case BBC's internal script loop is out of sync with ASSIST_SELECT!
                    self._post_handback_assist_at = time.time()
                else:
                    self._post_handback_assist_at = 0.0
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
            if not aborted_on_stop:
                self._peek_scene_since = None
                self._peek_last_frame = None
            else:
                # Retry on the next poll cycle (~1.5s) instead of resetting the stuck timer!
                self._last_peek_time = time.time()
            self._manual_trigger.clear()
            with self._lock:
                self.in_takeover = False

    def _resume_bbc_native(self) -> bool:
        """Start BBChannel and verify it really runs, without ever double-clicking the button.

        Each round re-reads the button state first. A round is only a "click" when the button
        still reads 『开始』; when the state cannot be read we wait instead of guessing.
        If the screen is locked the start is deferred: no simulated input can reach BBC while
        the lock screen owns the desktop, so we register a pending resume instead.
        """
        if self.ctrl.is_screen_locked():
            log.warning(
                "🖥️ 屏幕已锁定：锁屏会拦截所有模拟鼠标，BBC 的 Tk 按钮此刻点不动。"
                "已登记『待恢复』，解锁后会立刻自动恢复机刷。"
            )
            self._pending_resume = True
            self.status_text = "锁屏中，待解锁恢复BBC"
            return False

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
        state = self.ctrl.is_bbc_running(hwnd2)
        if state is True:
            log.info("BBChannel 已在运行，无需点击开始。")
            self.ctrl.confirm_bbc_start_popups(pid2, wait_s=3.0)
            self.status_text = "监护 BBC 机刷中"
            return True
        if state is None:
            # Do NOT blind-click: on an unreadable button a click can stop a running BBC.
            log.warning("BBChannel 按钮状态无法识别，本轮不点（盲点可能把运行中的 BBC 点停）。")
            self._pending_resume = True
            self.status_text = "待恢复BBC(状态读不出)"
            return False

        # ONE click per call. Previously this looped up to 3 times with a 2s gap; the logs show
        # 3 consecutive attempts failed 100% of the time and only kept stealing the foreground.
        log.info("🔄 自动点击 BBChannel「开始」，恢复原版高速机刷！")
        if self.ctrl.click_bbc_start_button(hwnd2, bbc_pid=pid2, want_running=True):
            self.ctrl.confirm_bbc_start_popups(pid2, wait_s=3.0)
            running_now = self.ctrl.is_bbc_running(hwnd2)
            if running_now is not True:
                # The click was accepted but BBC re-asked something (team mismatch etc.).
                # Wait a little longer instead of declaring failure — declaring failure here is
                # what fed the endless re-click loop.
                self.ctrl._wait_bbc_state(hwnd2, pid2, want=True, timeout=5.0)
                running_now = self.ctrl.is_bbc_running(hwnd2)
            log.info("BBChannel 启动核验: running=%s", running_now)
            self.status_text = "监护 BBC 机刷中" if running_now is not False else "待恢复BBC(启动未生效)"
            if running_now is False:
                self._pending_resume = True
                return False
            self._pending_resume = False
            return True
        # Refused on purpose (user typing / fullscreen / BBC not raiseable) or clicked and no
        # effect — both defer. Never loop here.
        deferred = getattr(self.ctrl, "_last_click_deferred", None)
        if deferred:
            log.info("⏸️ 本次不点击：%s。已登记『待恢复』，条件合适时自动继续。", deferred)
            self.status_text = f"待恢复BBC({deferred})"
        else:
            log.warning("点击后 BBC 未进入运行状态，登记『待恢复』交给退避重试，不再连续点击。")
            self.status_text = "待恢复BBC(点击未生效)"
        self._pending_resume = True
        return False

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
                    stopped = self.ctrl.click_bbc_start_button(
                        main_hwnd, bbc_pid=bbc_pid, want_running=False
                    )
                    if not stopped and self.ctrl.is_bbc_running(main_hwnd) is True:
                        why_now = getattr(self.ctrl, "_last_click_deferred", None) or "按钮不可点"
                        log.warning(
                            "⚠️ 停不下 BBChannel（%s），为避免和 BBC 抢模拟器控制权，"
                            "本次自愈放弃，条件合适后自动重试。", why_now
                        )
                        self.status_text = f"待自愈BBC({why_now})"
                        return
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
        if scene == Scene.TEAM_CONFIRM and self.auto_build_restricted_team:
            slots = analyze_team_slots(scr)
            if any(s == "restricted_empty" for s in slots) or any(s == "empty" for s in slots[:3]):
                return "提前检测到编队限制空位(需重新组队)"
        # Locked-NPC support screens lack '列表更新' (listupdatebtn.png), causing BBChannel to stall.
        # Re-verify after a short 0.35s pause so a mid-fade normal support screen never false-triggers.
        if scene == Scene.ASSIST_SELECT and self.vision.is_locked_npc_assist(scr):
            time.sleep(0.35)
            try:
                scr_re = dev.snapshot()
                if self.vision.is_locked_npc_assist(scr_re):
                    return "提前检测到锁NPC助战界面(无列表更新按钮)"
            except Exception:
                pass

        # Interlude anti-Free-Quest guard: active continuously while BBChannel runs!
        if self.interlude_guard:
            if scene == Scene.RUN_AGAIN:
                return "interlude_guard:检测到『连续出击』防误刷自由本"
            if scene == Scene.INTERLUDE_GOTO_STAGE:
                return "interlude_guard:检测到幕间总列表(前往故事的舞台)"
            if scene == Scene.INTERLUDE_MENU:
                # Chapter stage map with top-left '前往幕间物语' -> color-check brown Interlude vs green Free Quest / red Rank Up (0 Token)!
                if self.vision.match(scr, self.vision.ipath("gotoInterlude.png"), roi=(0, 80, 360, 320), threshold=0.75).found:
                    top_kind = classify_stage_top_quest(scr)
                    if top_kind == "free_quest":
                        return "interlude_guard:章节舞台仅剩绿色『自由关卡』，立刻退回幕间总列表"
                    if top_kind == "rankup":
                        return "interlude_guard:章节舞台顶部是红色『强化任务/非幕间』，立刻退回幕间总列表"
                    if top_kind == "interlude":
                        return "interlude_guard:章节舞台检测到棕色『幕间物语』，0-Token 安全点入并交还"
                    return "interlude_guard:检测到章节舞台防误点自由关卡"
                # Chaldea Gate hub ('迦勒底之门'): stop BBC before it clicks '强化任务' ('消耗AP0!') and enter brown '幕间物语'!
                if self.vision.find_chaldea_gate_interlude_button(scr) is not None:
                    return "interlude_guard:检测到『迦勒底之门』，暂停BBC防误入强化任务并直进棕色『幕间物语』"
                # Accidentally entered '强化任务' or '每日任务' red quest list -> stop BBC immediately & exit!
                non_inter = self.vision.detect_non_interlude_quest_list(scr)
                if non_inter is not None:
                    return f"interlude_guard:检测到误入『强化任务/每日任务』列表({non_inter})，立刻停BBC并退出"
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
            if scene == Scene.INTERLUDE_MENU:
                limit_s = min(self.preempt_stuck_s, 8.0)
            elif scene == Scene.ASSIST_SELECT and (now - self._post_handback_assist_at) <= 30.0:
                # Right after a no-stop Interlude-guard handback onto ASSIST_SELECT, rescue quickly (~5s)
                # if BBChannel's internal loop was out of sync with ASSIST_SELECT!
                limit_s = min(self.preempt_stuck_s, 5.0)
            else:
                limit_s = self.preempt_stuck_s
            if diff < 3.5 and (now - self._peek_scene_since) >= limit_s:
                if scene == Scene.INTERLUDE_MENU and self.interlude_guard:
                    return f"interlude_guard:幕间列表静止({int(now - self._peek_scene_since)}s)"
                return f"提前检测到{scene.value}静止卡住({int(now - self._peek_scene_since)}s)"
            if diff >= 3.5:
                self._peek_scene_since = now
        else:
            self._peek_scene_since = None
            self._peek_last_frame = None
            if scene in (Scene.BATTLE_MAIN, Scene.BATTLE_CARDS, Scene.STORY_SKIP, Scene.LOADING):
                self._post_handback_assist_at = 0.0
        return None

    def monitor_loop(self) -> None:
        log.info("🛡️ BBC + AI 协同监护器已启动，正在监听 BBChannel.exe ...")
        while not self._stop_all.is_set():
            try:
                self._monitor_step()
            except Exception as e:
                log.exception("监护循环发生偶发异常（自动恢复）: %s", e)
                time.sleep(1.0)

    def _try_pending_resume(self, bbc_pid: int, main_hwnd: int) -> None:
        """Retry the owed BBC Start once the desktop is usable again.

        Backoff is exponential (5s → 120s) and the whole episode is capped by WALL-CLOCK time,
        not by attempt count: the old "60 tries" limit silently meant ~48 minutes, because a
        single attempt already took ~48s. Lock-screen time deliberately does not consume the
        budget — leaving the desk overnight must not exhaust it before you come back.
        """
        if self.ctrl.is_bbc_running(main_hwnd) is True:
            self._pending_resume = False
            self._pending_tries = 0
            self._pending_first_try_at = 0.0
            self.status_text = "监护 BBC 机刷中"
            return
        if self.ctrl.is_screen_locked():
            self.status_text = "锁屏中，待解锁恢复BBC"
            time.sleep(2.0)
            return
        now = time.time()
        if now < self._pending_next_at:
            time.sleep(0.5)
            return
        ok_gate, why = self.ctrl.click_gate(min_idle=3.0)
        if not ok_gate:
            self.status_text = f"待恢复BBC({why})"
            time.sleep(1.0)
            return
        if self._pending_first_try_at <= 0.0:
            self._pending_first_try_at = now
        elif now - self._pending_first_try_at > self._pending_max_s:
            log.warning(
                "⚠️ 待恢复已持续 %.0f 分钟仍无法交还 BBC（最近原因：%s），停止自动重试。"
                "请手动点一次 BBC「开始」；若 BBC 停在『编制限制』，需先在游戏里编好队伍。",
                (now - self._pending_first_try_at) / 60.0, why,
            )
            self._pending_resume = False
            self._pending_tries = 0
            self._pending_first_try_at = 0.0
            self.status_text = "请手动点BBC开始"
            return
        backoff = min(5.0 * (2 ** min(self._pending_tries, 5)), 120.0)
        self._pending_tries += 1
        self._pending_next_at = now + backoff
        log.info(
            "▶️ 条件合适（%s），恢复 BBChannel（待恢复第 %d 次，下次间隔 %.0fs）",
            why, self._pending_tries, backoff,
        )
        if self._resume_bbc_native():
            self._pending_tries = 0
            self._pending_first_try_at = 0.0
            self._pending_resume = False

    def _monitor_step(self) -> None:
        bbc_pid, main_hwnd = self.ctrl.find_bbc_pid_and_main_hwnd()
        if not bbc_pid or not main_hwnd:
            self.status_text = "等待 BBChannel 启动..."
            time.sleep(1.0)
            return

        # 0. Deferred start: we owed BBC a Start click but the desktop was locked / user busy.
        if self._pending_resume:
            self._try_pending_resume(bbc_pid, main_hwnd)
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
            if action == "continue":
                # Before blindly letting BBC continue on '队伍配置错误！', check if FGO is actually
                # blocked by a '编制限制' popup or restricted/empty frontline slots!
                # If so: click OK on the BBC popup, STOP BBChannel, and let AI close the FGO popup & build the team.
                fgo_blocked_reason: Optional[str] = None
                try:
                    scr_chk = self._ensure_device().snapshot()
                    sc_chk, _ = self.vision.detect_scene(scr_chk)
                    if sc_chk == Scene.FORMATION_RESTRICTED:
                        fgo_blocked_reason = "队伍配置错误+编制限制弹窗"
                    elif sc_chk == Scene.TEAM_CONFIRM and self.auto_build_restricted_team:
                        slots_chk = analyze_team_slots(scr_chk)
                        if (
                            any(s == "restricted_empty" for s in slots_chk)
                            or any(s == "empty" for s in slots_chk[:3])
                            or any(s == "locked" for s in slots_chk[:3])
                        ):
                            fgo_blocked_reason = "队伍配置错误+编队限制/人数限制"
                except Exception:
                    pass

                self.ctrl.dismiss_dialog(dlg, preference=btn_pref)
                if fgo_blocked_reason:
                    log.warning(
                        "🚨 捕获『%s』且 FGO 正处于『%s』-> 已点『OK/确定』关闭 BBC 弹窗，立即停止 BBChannel 并接管关闭游戏弹窗/自动组队！",
                        dlg.title, fgo_blocked_reason,
                    )
                    time.sleep(0.45)
                    self._run_takeover_and_resume(
                        bbc_pid, main_hwnd, reason=fgo_blocked_reason, need_stop_bbc=True
                    )
                    return

                # Normal team mismatch (no FGO formation restriction popup) — answering OK keeps native farm alive.
                now_c = time.time()
                if now_c - getattr(self, "_last_team_mismatch_log_at", 0.0) > 60.0:
                    self._last_team_mismatch_log_at = now_c
                    body = (dlg.body or "").replace("\n", " ")
                    log.warning(
                        "⚠️ BBChannel 队伍与配置不符，已点『确定』让它用场上队伍继续刷（不中断机刷）。"
                        "若要严格按配置，请自己把队伍改回来。详情: %s", body[:160],
                    )
                time.sleep(0.8)
                return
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
                # Rate-limit: this branch is re-entered every ~2s for as long as the dialog
                # stays open, which produced 10 minutes of identical log lines per incident.
                now_t = time.time()
                if now_t - getattr(self, "_last_intentional_log_at", 0.0) > 60.0:
                    self._last_intentional_log_at = now_t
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
                needs_stop = interlude_guard_needs_stop(clean_reason)
                if needs_stop:
                    log.warning("🛡️ [防误刷自由本] %s -> 暂停 BBC 并安全退回幕间总列表！", clean_reason)
                else:
                    # 正常幕间流程：不停 BBC。停它需要真实鼠标 + 抢焦点，日志证明基本都失败，
                    # 而失败就等于把连刷打断一次。改为直接 0-Token 点击后交还。
                    log.info(
                        "🛡️ [幕间守卫] %s -> 不停 BBC，直接 0-Token 点击后交还（BBC 继续后台刷）",
                        clean_reason,
                    )
                self._run_takeover_and_resume(
                    bbc_pid,
                    main_hwnd,
                    reason=clean_reason,
                    need_stop_bbc=needs_stop,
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

        self.auto_team_btn = tk.Button(
            top_row,
            text="自建队: 开",
            font=("Microsoft YaHei UI", 8, "bold"),
            fg="#FFFFFF",
            bg="#7D3C98",
            activebackground="#633974",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=5,
            pady=2,
            cursor="hand2",
            command=self._on_toggle_auto_team,
        )
        self.auto_team_btn.pack(side="left", padx=(4, 0))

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

    def _on_toggle_auto_team(self) -> None:
        self.sup.set_auto_build_restricted_team(not self.sup.auto_build_restricted_team)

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

        if self.sup.auto_build_restricted_team:
            self.auto_team_btn.configure(text="自建队: 开", bg="#7D3C98")
        else:
            self.auto_team_btn.configure(text="自建队: 关", bg="#5C6370")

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
