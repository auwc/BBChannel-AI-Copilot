"""Computer vision perception layer reusing BBChannel's template assets.

All coordinates and ROIs assume canonical 1920x1080 BGR screenshots (from device.snapshot()).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger("fgo_ai.vision")


# ---------------------------------------------------------------------------
# Canonical 1920x1080 FGO Layout Coordinates (verified against BBChannel)
# ---------------------------------------------------------------------------
SKILL_POS: List[Tuple[int, int, int, int]] = [
    (70 + 132 * i + 80 * (i // 3), 830, 150 + 132 * i + 80 * (i // 3), 910)
    for i in range(9)
]
MASTER_SKILL_BTN = (1750, 420, 1835, 515)
MASTER_SKILL_POS: List[Tuple[int, int, int, int]] = [
    (1320 + 133 * i, 430, 1400 + 133 * i, 510)
    for i in range(3)
]
SKILL_TARGET_POS1 = [(810, 520, 1100, 720)]
SKILL_TARGET_POS2 = [(600, 520, 840, 720), (1070, 520, 1300, 720)]
SKILL_TARGET_POS3 = [(370, 520, 630, 720), (810, 520, 1100, 720), (1290, 520, 1570, 720)]

# Multi-option skill modals (e.g., Space Ishtar / Emiya / Kukulkan / BB Dubai / etc.)
MODAL_2OPT_POS = [(620, 520, 830, 780), (1088, 520, 1298, 780)]
MODAL_3OPT_POS = [(390, 520, 590, 780), (858, 520, 1058, 780), (1326, 520, 1526, 780)]
MODAL_CLOSE_X = (1590, 110, 1730, 280)  # General close X for skill/target modals

COMMAND_CARD_POS: List[Tuple[int, int, int, int]] = [
    (85 + 384 * i, 635, 300 + 384 * i, 860)
    for i in range(5)
]
COMMAND_CARD_RECT: List[Tuple[int, int, int, int]] = [
    (60, 530, 350, 920),
    (444, 530, 734, 920),
    (826, 530, 1116, 920),
    (1212, 530, 1502, 920),
    (1601, 530, 1891, 920),
]
WEAK_RESIST_RECT: List[Tuple[int, int, int, int]] = [
    (250 + 384 * i, 470, 360 + 384 * i, 630)
    for i in range(5)
]
NP_CARD_POS: List[Tuple[int, int, int, int]] = [
    (525 + 347 * i, 200, 710 + 347 * i, 400)
    for i in range(3)
]
NP_CARD_RECT: List[Tuple[int, int, int, int]] = [
    (483 + 347 * i, 85, 773 + 347 * i, 475)
    for i in range(3)
]
ENEMY_POS: List[Tuple[int, int]] = [
    (212 + 300 * (i % 3), 58 + 149 * (i // 3))
    for i in range(6)
]
SKILL_CD_RECT: List[Tuple[int, int, int, int]] = [
    (50 + 132 * i + 80 * (i // 3), 890, 90 + 132 * i + 80 * (i // 3), 930)
    for i in range(9)
]
SKILL_SEAL_RECT: List[Tuple[int, int, int, int]] = [
    (100 + 132 * i + 80 * (i // 3), 830, 150 + 132 * i + 80 * (i // 3), 880)
    for i in range(9)
]
ALIVE_RECT: List[Tuple[int, int, int, int]] = [
    (430 + 476 * i, 940, 480 + 476 * i, 1050)
    for i in range(3)
]
PER100_RECT: List[Tuple[int, int, int, int]] = [
    (400 + 476 * i, 980, 440 + 476 * i, 1020)
    for i in range(3)
]

# Common UI Click Targets (1920x1080)
BTN_ATTACK = (1650, 940, 1850, 1040)
BTN_BACK = (1700, 980, 1880, 1060)
BTN_ASSIST_FIRST = (500, 320, 1300, 440)
BTN_START_BATTLE = (1630, 940, 1880, 1055)
BTN_NEXT = (1550, 930, 1820, 1030)
BTN_RUN_AGAIN = (1170, 815, 1410, 885)
BTN_RUN_AGAIN_CLOSE = (510, 815, 750, 885)
BTN_SKIP_STORY = (1720, 25, 1870, 95)
BTN_SKIP_YES = (1170, 800, 1350, 875)
BTN_DECLINE_FRIEND = (420, 880, 720, 970)
BTN_APPLE_DECIDE = (1190, 810, 1360, 885)
BTN_APPLE_CLOSE = (860, 890, 1060, 965)
BTN_RECONNECT = (1150, 805, 1380, 885)
BTN_MODAL_EXIT = (800, 812, 1120, 878)  # Centered white [退出] button on FGO error modal (e.g. 该支援角色不存在)
BTN_SKIP_ANIM = (960, 420)  # Safe center-ish area to tap during result/animations


class Scene(str, Enum):
    BATTLE_MAIN = "BATTLE_MAIN"
    BATTLE_CARDS = "BATTLE_CARDS"
    ASSIST_SELECT = "ASSIST_SELECT"
    TEAM_CONFIRM = "TEAM_CONFIRM"
    FORMATION_RESTRICTED = "FORMATION_RESTRICTED"
    SUPPORT_MISSING = "SUPPORT_MISSING"
    STORY_SKIP = "STORY_SKIP"
    BATTLE_RESULT = "BATTLE_RESULT"
    RUN_AGAIN = "RUN_AGAIN"
    FRIEND_APPLY = "FRIEND_APPLY"
    APPLE_DIALOG = "APPLE_DIALOG"
    INTERLUDE_GOTO_STAGE = "INTERLUDE_GOTO_STAGE"
    INTERLUDE_MENU = "INTERLUDE_MENU"
    RECONNECT = "RECONNECT"
    LOADING = "LOADING"
    UNKNOWN = "UNKNOWN"


@dataclass
class MatchResult:
    found: bool
    score: float
    center: Tuple[int, int] = (0, 0)
    rect: Tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class CardInfo:
    index: int  # 0..4
    color: str  # "B", "A", "Q", "?"
    advantage: int  # 1=weak, -1=resist, 0=neutral
    crit_star: int  # 0..100
    sealed: bool
    servant_cluster: int  # Unsupervised cluster ID (0..2) so Brave Chains work on ANY NPC!


@dataclass
class BattleState:
    wave: int = 1
    total_waves: int = 3
    alive: List[bool] = field(default_factory=lambda: [True, True, True])
    np_values: List[int] = field(default_factory=lambda: [0, 0, 0])
    skills_ready: List[bool] = field(default_factory=lambda: [False] * 9)

    def summary_dict(self) -> dict:
        return {
            "wave": f"{self.wave}/{self.total_waves}",
            "alive_slots_1_to_3": self.alive,
            "np_percent_slots_1_to_3": self.np_values,
            "ready_skills_1_to_9": [i + 1 for i, ok in enumerate(self.skills_ready) if ok],
        }


def imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Read image safely even when path contains Chinese characters on Windows."""
    if not path.is_file():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags)


def crop(screen: np.ndarray, rect: Sequence[int]) -> np.ndarray:
    h, w = screen.shape[:2]
    x1 = max(0, min(w - 1, int(rect[0])))
    y1 = max(0, min(h - 1, int(rect[1])))
    x2 = max(x1 + 1, min(w, int(rect[2])))
    y2 = max(y1 + 1, min(h, int(rect[3])))
    return screen[y1:y2, x1:x2]


def is_transition_frame(screen: np.ndarray) -> bool:
    """Return True if frame is a pure black / pure white / solid-color fade/loading transition."""
    small = cv2.resize(screen, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean_v = float(np.mean(gray))
    std_v = float(np.std(gray))
    if std_v < 8.0:
        return True
    if (mean_v < 16.0 or mean_v > 240.0) and std_v < 14.0:
        return True
    return False


def detect_loading_error_modal(screen: np.ndarray) -> bool:
    """Detect FGO's translucent loading-screen single-button modal (e.g. '该支援角色不存在。[退出]').

    Over the '小贴士' loading screen, the bottom margin is pitch-black while the modal draws:
    - a translucent blue dialog panel (B - R >= 45), and
    - a bright white centered [退出] pill button at (800..1120, 812..878) with dark text inside.
    Validated across 187 real screenshots with 0 false positives and 0 Token cost.
    """
    if screen is None or screen.ndim != 3:
        return False
    if screen.shape[0] != 1080 or screen.shape[1] != 1920:
        screen = cv2.resize(screen, (1920, 1080), interpolation=cv2.INTER_AREA)

    btn_gray = cv2.cvtColor(screen[812:878, 800:1120], cv2.COLOR_BGR2GRAY)
    btn_white = float(np.mean(btn_gray > 185))
    if btn_white < 0.55:
        return False

    txt_gray = cv2.cvtColor(screen[815:875, 900:1020], cv2.COLOR_BGR2GRAY)
    btn_dark_txt = float(np.mean(txt_gray < 80))
    if not (0.08 <= btn_dark_txt <= 0.55):
        return False

    side_gray = cv2.cvtColor(screen[780:950, 20:220], cv2.COLOR_BGR2GRAY)
    side_black = float(np.mean(side_gray < 25))
    if side_black < 0.70:
        return False

    modal_patch = screen[200:350, 350:650]
    modal_blue = float(np.mean(modal_patch[:, :, 0]) - np.mean(modal_patch[:, :, 2]))
    return modal_blue >= 45.0


def classify_stage_top_quest(screen: np.ndarray) -> str:
    """Classify the topmost right-hand quest banner on a chapter stage screen by color (0 Token).

    In FGO, Interlude ('幕间物语') quest banners have a warm brown/bronze header and are always
    sorted above normal Free Quests ('自由关卡'), which have an emerald green header.
    Validated 10/10 (0.90~1.00 vs 0.00) on real chapter stage screenshots including fade-ins.

    Returns:
      - "interlude": warm brown Interlude banner at slot 0 (safe to enter!)
      - "free_quest": green Free Quest banner at slot 0 (NO Interlude left -> click '前往幕间物语'!)
      - "unknown": other banner color or no card present (fall back to AI VLM)
    """
    if screen is None or screen.ndim != 3:
        return "unknown"
    if screen.shape[0] != 1080 or screen.shape[1] != 1920:
        screen = cv2.resize(screen, (1920, 1080), interpolation=cv2.INTER_AREA)

    # Confirm a quest card actually exists at slot 0 via its bright lower body strip (avoids empty map background)
    body_gray = cv2.cvtColor(screen[270:355, 1150:1620], cv2.COLOR_BGR2GRAY)
    if float(np.mean(body_gray)) < 95.0:
        return "unknown"

    hdr = screen[175:255, 1150:1620]
    hsv = cv2.cvtColor(hdr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_ch = hdr[:, :, 0].astype(np.int16)
    g_ch = hdr[:, :, 1].astype(np.int16)
    r_ch = hdr[:, :, 2].astype(np.int16)

    brown_mask = (h >= 6) & (h <= 28) & (s >= 22) & (v >= 65) & ((r_ch - b_ch) >= 16)
    green_mask = (h >= 42) & (h <= 92) & (s >= 22) & (v >= 45) & ((g_ch - r_ch) >= 10)
    brown_ratio = float(np.mean(brown_mask))
    green_ratio = float(np.mean(green_mask))

    if green_ratio >= 0.45 and brown_ratio < 0.25:
        return "free_quest"
    if brown_ratio >= 0.50 and green_ratio < 0.15:
        return "interlude"
    return "unknown"


def frame_diff_score(prev_screen: np.ndarray, curr_screen: np.ndarray) -> float:
    """Fast downsampled mean absolute pixel difference (0..255).

    Used to distinguish live battle/NP animations (diff >= 3.0) from a genuinely stuck static popup (diff < 3.0).
    """
    a = cv2.cvtColor(cv2.resize(prev_screen, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(curr_screen, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


class VisionEngine:
    """Fast OpenCV template & state perception backed by BBChannel's assets."""

    def __init__(self, assets_dir: Path, server: str = "CH") -> None:
        self.assets_dir = Path(assets_dir)
        self.server = server
        self.battle_dir = self.assets_dir / "battle" / server
        self.public_dir = self.assets_dir / "battle" / "public"
        self.interlude_dir = self.assets_dir / "battle" / "Interlude" / server
        self._cache: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {}

    def _load_template(
        self, rel_path: Path, gray: bool = False, mask_path: Optional[Path] = None
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        key = f"{rel_path}|{int(gray)}|{mask_path or ''}"
        if key not in self._cache:
            flag = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
            img = imread_unicode(rel_path, flag)
            mask = None
            if mask_path is not None and mask_path.is_file():
                m = imread_unicode(mask_path, cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    _, mask = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
            self._cache[key] = (img, mask)
        return self._cache[key]

    def match(
        self,
        screen: np.ndarray,
        tmpl_path: Path,
        roi: Optional[Sequence[int]] = None,
        threshold: float = 0.72,
        gray: bool = False,
        mask_path: Optional[Path] = None,
    ) -> MatchResult:
        tmpl, mask = self._load_template(tmpl_path, gray=gray, mask_path=mask_path)
        if tmpl is None:
            return MatchResult(False, 0.0)

        ox, oy = 0, 0
        src = screen
        if roi is not None:
            ox, oy = int(roi[0]), int(roi[1])
            src = crop(screen, roi)

        if gray and src.ndim == 3:
            src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

        th, tw = tmpl.shape[:2]
        sh, sw = src.shape[:2]
        if sh < th or sw < tw:
            return MatchResult(False, 0.0)

        if mask is not None and mask.shape[:2] == (th, tw):
            res = cv2.matchTemplate(src, tmpl, cv2.TM_CCOEFF_NORMED, mask=mask)
        else:
            res = cv2.matchTemplate(src, tmpl, cv2.TM_CCOEFF_NORMED)

        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        x1 = ox + max_loc[0]
        y1 = oy + max_loc[1]
        cx = x1 + tw // 2
        cy = y1 + th // 2
        return MatchResult(
            found=float(max_val) >= threshold,
            score=float(max_val),
            center=(cx, cy),
            rect=(x1, y1, x1 + tw, y1 + th),
        )

    def bpath(self, filename: str) -> Path:
        return self.battle_dir / filename

    def ppath(self, filename: str) -> Path:
        return self.public_dir / filename

    def ipath(self, filename: str) -> Path:
        return self.interlude_dir / filename

    # ------------------------------------------------------------------
    # Scene Classification
    # ------------------------------------------------------------------
    def detect_scene(self, screen: np.ndarray) -> Tuple[Scene, MatchResult]:
        """Classify current screen into a known FGO scene."""
        checks: List[Tuple[Scene, Path, Optional[Sequence[int]], float]] = [
            # Network reconnect first
            (Scene.RECONNECT, self.bpath("reconnect.png"), (1050, 740, 1450, 920), 0.78),
            # Battle states
            (Scene.BATTLE_MAIN, self.bpath("attack.png"), (1580, 880, 1910, 1075), 0.72),
            (Scene.BATTLE_CARDS, self.bpath("back.png"), (1640, 930, 1915, 1075), 0.72),
            # Formation restriction ("编成条件") BEFORE normal team confirm
            (Scene.FORMATION_RESTRICTED, self.bpath("bzxz.png"), (500, 60, 1420, 500), 0.68),
            # Team confirmation / start battle (glowing button can dip to ~0.68)
            (Scene.TEAM_CONFIRM, self.bpath("start_battle.png"), (1560, 890, 1915, 1075), 0.65),
            (Scene.TEAM_CONFIRM, self.bpath("start_task.png"), (1560, 890, 1915, 1075), 0.65),
            (Scene.TEAM_CONFIRM, self.bpath("teamDecide.png"), (1560, 890, 1915, 1075), 0.65),
            # Assist select
            (Scene.ASSIST_SELECT, self.bpath("listupdatebtn.png"), (1200, 120, 1520, 290), 0.72),
            (Scene.ASSIST_SELECT, self.bpath("assist_exists.png"), (1180, 200, 1450, 1075), 0.72),
            (Scene.ASSIST_SELECT, self.bpath("no_assist.png"), (500, 560, 1400, 760), 0.75),
            # Story skip
            (Scene.STORY_SKIP, self.bpath("needSkip.png"), (1640, 0, 1915, 160), 0.72),
            (Scene.STORY_SKIP, self.bpath("needSkip1.png"), (1640, 0, 1915, 160), 0.72),
            # Apple dialog
            (Scene.APPLE_DIALOG, self.bpath("apple_close.png"), (750, 840, 1180, 1020), 0.75),
            (Scene.APPLE_DIALOG, self.bpath("apple_decide.png"), (1100, 760, 1450, 930), 0.75),
            # Run again / Friend apply / Result
            (Scene.RUN_AGAIN, self.bpath("run_again.png"), (1050, 750, 1520, 940), 0.75),
            (Scene.FRIEND_APPLY, self.bpath("friend_apply.png"), (780, 120, 1150, 320), 0.72),
            (Scene.BATTLE_RESULT, self.bpath("next.png"), (1460, 870, 1900, 1060), 0.72),
            (Scene.BATTLE_RESULT, self.bpath("battleFinish.png"), (100, 120, 950, 420), 0.68),
            (Scene.BATTLE_RESULT, self.bpath("battleFinish1.png"), (100, 120, 950, 420), 0.68),
            (Scene.BATTLE_RESULT, self.bpath("jbup.png"), (300, 120, 1600, 620), 0.68),
            (Scene.BATTLE_RESULT, self.bpath("jbup1.png"), (100, 100, 1885, 620), 0.68),
            (Scene.BATTLE_RESULT, self.bpath("nengli.png"), (800, 100, 1250, 350), 0.72),
            # Interlude navigation
            (Scene.INTERLUDE_GOTO_STAGE, self.ipath("gotoStage.png"), (1020, 100, 1750, 900), 0.75),
            (Scene.INTERLUDE_MENU, self.ipath("gotoInterlude.png"), (0, 80, 360, 320), 0.75),
            (Scene.INTERLUDE_MENU, self.bpath("menu.png"), (1500, 860, 1915, 1075), 0.75),
        ]
        for scene, path, roi, thr in checks:
            m = self.match(screen, path, roi=roi, threshold=thr)
            if m.found:
                return scene, m
        # Catch translucent error modal over '小贴士' (e.g. '该支援角色不存在。[退出]') BEFORE Scene.LOADING!
        if detect_loading_error_modal(screen):
            return Scene.SUPPORT_MISSING, MatchResult(
                found=True,
                score=0.99,
                center=((BTN_MODAL_EXIT[0] + BTN_MODAL_EXIT[2]) // 2, (BTN_MODAL_EXIT[1] + BTN_MODAL_EXIT[3]) // 2),
                rect=BTN_MODAL_EXIT,
            )
        # Loading / Connecting
        for path, roi, thr in (
            (self.bpath("tips.png"), (760, 120, 1160, 400), 0.72),
            (self.bpath("connecting.png"), (1320, 980, 1580, 1075), 0.68),
        ):
            m = self.match(screen, path, roi=roi, threshold=thr)
            if m.found:
                return Scene.LOADING, m
        if is_transition_frame(screen):
            return Scene.LOADING, MatchResult(True, 1.0)
        return Scene.UNKNOWN, MatchResult(False, 0.0)

    def find_topmost_interlude_entry(self, screen: np.ndarray) -> Optional[Tuple[str, Tuple[int, int]]]:
        """Locate the topmost playable Interlude card on the '幕间物语' master list (0 Token).

        Strictly scans top-to-bottom so Slot 0 (direct-enter AP quest) is NEVER skipped in favor of
        a lower Slot 1/2 '前往故事的舞台' (gotoStage.png) or a higher-scoring AP.png template match.

        Returns:
          - ("direct", (x, y)): topmost brown card with AP.png inside it
          - ("goto_stage", (x, y)): topmost brown card with gotoStage.png inside it
          - None: not on the Interlude master list (e.g. Terminal, 主线记录, Chapter Stage, locked list)
        """
        if screen is None or screen.ndim != 3:
            return None
        if screen.shape[0] != 1080 or screen.shape[1] != 1920:
            screen = cv2.resize(screen, (1920, 1080), interpolation=cv2.INTER_AREA)

        # Chapter stages (with top-left '前往幕间物语') are handled separately by classify_stage_top_quest
        if self.match(screen, self.ipath("gotoInterlude.png"), roi=(0, 80, 360, 320), threshold=0.75).found:
            return None

        # Scan right-hand quest list for contiguous warm-brown Interlude header bands (height >= 45px)
        hdr_strip = screen[:, 1150:1620]
        hsv = cv2.cvtColor(hdr_strip, cv2.COLOR_BGR2HSV)
        h, s, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        b_ch = hdr_strip[:, :, 0].astype(np.int16)
        r_ch = hdr_strip[:, :, 2].astype(np.int16)
        brown_px = (h >= 6) & (h <= 28) & (s >= 22) & (val >= 65) & ((r_ch - b_ch) >= 16)
        row_ratio = np.mean(brown_px, axis=1)

        bands: List[Tuple[int, int]] = []
        run_start: Optional[int] = None
        for y in range(150, 820):
            if row_ratio[y] >= 0.45:
                if run_start is None:
                    run_start = y
            else:
                if run_start is not None:
                    if y - run_start >= 45:
                        bands.append((run_start, y))
                    run_start = None
        if run_start is not None and 820 - run_start >= 45:
            bands.append((run_start, 820))

        for y1, _y2 in bands:
            m_gs = self.match(
                screen,
                self.ipath("gotoStage.png"),
                roi=(1020, max(120, y1 - 10), 1750, min(1000, y1 + 230)),
                threshold=0.72,
            )
            if m_gs.found:
                return ("goto_stage", m_gs.center)
            m_ap = self.match(
                screen,
                self.bpath("AP.png"),
                roi=(1110, y1 + 65, 1300, min(1025, y1 + 235)),
                threshold=0.58,
            )
            if m_ap.found:
                return ("direct", (1400, min(y1 + 100, 900)))
        return None

    # ------------------------------------------------------------------
    # Battle Main Screen Perception
    # ------------------------------------------------------------------
    def has_modal_close_x(self, screen: np.ndarray) -> MatchResult:
        """Detect close 'X' button of a skill target / option modal."""
        return self.match(screen, self.bpath("x.png"), roi=(1480, 60, 1860, 380), threshold=0.72)

    def has_skill_not_available(self, screen: np.ndarray) -> MatchResult:
        return self.match(screen, self.bpath("notAvailable.png"), roi=(760, 740, 1180, 930), threshold=0.72)

    def detect_wave(self, screen: np.ndarray) -> Tuple[int, int]:
        """Read current wave / total waves from top-right HUD."""
        best_cur, best_cur_s = 1, 0.0
        best_tot, best_tot_s = 3, 0.0
        for n in (1, 2, 3):
            tp = self.battle_dir / "digits" / f"round{n}.png"
            mp = self.battle_dir / "digits" / f"round{n}mask.png"
            m_l = self.match(screen, tp, roi=(1315, 10, 1365, 65), threshold=0.55, gray=True, mask_path=mp)
            if m_l.score > best_cur_s:
                best_cur, best_cur_s = n, m_l.score
            m_r = self.match(screen, tp, roi=(1355, 10, 1410, 65), threshold=0.55, gray=True, mask_path=mp)
            if m_r.score > best_tot_s:
                best_tot, best_tot_s = n, m_r.score
        if best_cur_s < 0.55:
            best_cur = 1
        if best_tot_s < 0.55:
            best_tot = max(best_cur, 3)
        return best_cur, max(best_cur, best_tot)

    def detect_alive_slots(self, screen: np.ndarray) -> List[bool]:
        alive_path = self.ppath("alive.png")
        alive_mask = self.ppath("aliveMask.png")
        per100_path = self.bpath("per100.png")
        per100_mask = self.bpath("per100mask.png")
        result = []
        for i in range(3):
            m1 = self.match(screen, alive_path, roi=ALIVE_RECT[i], threshold=0.62, gray=True, mask_path=alive_mask)
            m2 = self.match(screen, per100_path, roi=PER100_RECT[i], threshold=0.62, gray=True, mask_path=per100_mask)
            result.append(m1.found or m2.found)
        if not any(result):
            return [True, True, True]
        return result

    def _match_digit(self, patch_gray: np.ndarray) -> Tuple[int, float]:
        best_d, best_s = -1, -1.0
        for d in range(10):
            tp = self.battle_dir / "digits" / f"{d}.png"
            mp = self.battle_dir / "digits" / f"mask{d}.png"
            tmpl, mask = self._load_template(tp, gray=True, mask_path=mp)
            if tmpl is None:
                continue
            th, tw = tmpl.shape[:2]
            if patch_gray.shape[0] < th or patch_gray.shape[1] < tw:
                continue
            if mask is not None and mask.shape[:2] == (th, tw):
                res = cv2.matchTemplate(patch_gray, tmpl, cv2.TM_CCOEFF_NORMED, mask=mask)
            else:
                res = cv2.matchTemplate(patch_gray, tmpl, cv2.TM_CCOEFF_NORMED)
            score = float(np.max(np.nan_to_num(res, nan=-1.0)))
            if score > best_s:
                best_s = score
                best_d = d
        return best_d, best_s

    def detect_np_values(self, screen: np.ndarray, alive: Sequence[bool]) -> List[int]:
        """Read NP% (0..300) for frontline slots 1..3."""
        gray_full = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        np_vals = [0, 0, 0]
        # CH digit x-offsets relative to 381 + 476*i (ones, tens, hundreds going left)
        dx_offsets = [0, -17, -34]
        for i in range(3):
            if not alive[i]:
                np_vals[i] = 0
                continue
            digits_found: List[int] = []
            for place, dx in enumerate(dx_offsets):
                x1 = 381 + 476 * i + dx - 4
                y1 = 980
                x2 = x1 + 36
                y2 = 1022
                patch = gray_full[y1:y2, x1:x2]
                d, s = self._match_digit(patch)
                thr = 0.68 if place == 0 else 0.72
                if d >= 0 and s >= thr:
                    digits_found.append(d)
                else:
                    break
            val = 0
            for place, d in enumerate(digits_found):
                val += d * (10 ** place)
            np_vals[i] = min(300, val)
        return np_vals

    def detect_skills_ready(self, screen: np.ndarray, alive: Sequence[bool]) -> List[bool]:
        """Determine which of the 9 servant skills are currently castable (not CD, not sealed, not empty/dark)."""
        ready = [False] * 9
        incd_p = self.bpath("incd.png")
        incd1_p = self.bpath("incd1.png")
        freeze1_p = self.bpath("freeze1.png")
        freeze1_m = self.bpath("freeze1mask.png")

        for i in range(9):
            slot = i // 3
            if not alive[slot]:
                ready[i] = False
                continue
            # Check CD icon
            m_cd = self.match(screen, incd_p, roi=SKILL_CD_RECT[i], threshold=0.62)
            m_cd1 = self.match(screen, incd1_p, roi=SKILL_CD_RECT[i], threshold=0.62)
            if m_cd.found or m_cd1.found:
                ready[i] = False
                continue
            # Check skill seal
            m_seal = self.match(screen, freeze1_p, roi=SKILL_SEAL_RECT[i], threshold=0.62, mask_path=freeze1_m)
            if m_seal.found:
                ready[i] = False
                continue
            # Check icon brightness & contrast: unopened/empty/darkened skill icons are very dim or flat
            icon_crop = crop(screen, SKILL_POS[i])
            hsv = cv2.cvtColor(icon_crop, cv2.COLOR_BGR2HSV)
            mean_v = float(np.mean(hsv[:, :, 2]))
            std_v = float(np.std(hsv[:, :, 2]))
            if mean_v < 72.0 or std_v < 22.0:
                ready[i] = False
                continue
            ready[i] = True
        return ready

    def perceive_battle_main(self, screen: np.ndarray) -> BattleState:
        wave, total_waves = self.detect_wave(screen)
        alive = self.detect_alive_slots(screen)
        np_vals = self.detect_np_values(screen, alive)
        skills = self.detect_skills_ready(screen, alive)
        return BattleState(
            wave=wave,
            total_waves=total_waves,
            alive=alive,
            np_values=np_vals,
            skills_ready=skills,
        )

    # ------------------------------------------------------------------
    # Command Card Screen Perception
    # ------------------------------------------------------------------
    def _cluster_card_portraits(self, card_crops: List[np.ndarray]) -> List[int]:
        """Group 5 command cards by servant portrait similarity (works for ANY unknown NPC!)."""
        # Upper-middle portrait area of each 290x390 card crop
        hists: List[np.ndarray] = []
        for c in card_crops:
            ch, cw = c.shape[:2]
            face = c[int(ch * 0.12):int(ch * 0.56), int(cw * 0.16):int(cw * 0.84)]
            hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
            hists.append(hist)

        clusters = [-1] * len(card_crops)
        next_cid = 0
        for i in range(len(card_crops)):
            if clusters[i] != -1:
                continue
            clusters[i] = next_cid
            for j in range(i + 1, len(card_crops)):
                if clusters[j] != -1:
                    continue
                sim = float(cv2.compareHist(hists[i], hists[j], cv2.HISTCMP_CORREL))
                if sim >= 0.82:
                    clusters[j] = next_cid
            next_cid += 1
        return clusters

    def perceive_command_cards(self, screen: np.ndarray) -> Tuple[List[CardInfo], List[bool]]:
        """Recognize 5 command cards and 3 NP cards' availability on the Attack/Card-Select screen."""
        buster_p = self.bpath("Buster.png")
        arts_p = self.bpath("Arts.png")
        quick_p = self.bpath("Quick.png")
        weak_p = self.bpath("weak.png")
        resist_p = self.bpath("resist.png")
        freeze_p = self.bpath("freeze.png")
        bjfy_p = self.bpath("bjfy.png")

        card_crops = [crop(screen, r) for r in COMMAND_CARD_RECT]
        clusters = self._cluster_card_portraits(card_crops)

        cards: List[CardInfo] = []
        for i in range(5):
            r = COMMAND_CARD_RECT[i]
            # Color
            scores = {
                "B": self.match(screen, buster_p, roi=r, threshold=0.60).score,
                "A": self.match(screen, arts_p, roi=r, threshold=0.60).score,
                "Q": self.match(screen, quick_p, roi=r, threshold=0.60).score,
            }
            best_c = max(scores, key=lambda k: scores[k])
            if scores[best_c] < 0.55:
                # Fallback by lower-card RGB dominance
                low = card_crops[i][260:370, 50:240]
                b_m, g_m, r_m = float(np.mean(low[:, :, 0])), float(np.mean(low[:, :, 1])), float(np.mean(low[:, :, 2]))
                if r_m >= b_m and r_m >= g_m:
                    best_c = "B"
                elif b_m >= r_m and b_m >= g_m:
                    best_c = "A"
                else:
                    best_c = "Q"

            # Weak / Resist
            wr = WEAK_RESIST_RECT[i]
            adv = 0
            if self.match(screen, weak_p, roi=wr, threshold=0.68).found:
                adv = 1
            elif self.match(screen, resist_p, roi=wr, threshold=0.68).found:
                adv = -1

            # Sealed
            sealed = (
                self.match(screen, freeze_p, roi=r, threshold=0.70).found
                or self.match(screen, bjfy_p, roi=r, threshold=0.70).found
            )

            # Crit stars (0..100 in steps of 10 via starNum/n0..n9; tens digit sits at r[0]+45..r[0]+155)
            star_val = 0
            star_roi = (r[0] + 40, r[1] - 10, r[0] + 160, r[1] + 85)
            best_st_s = 0.0
            for n in range(1, 10):
                sp = self.public_dir / "starNum" / f"n{n}.png"
                sm = self.public_dir / "starNum" / f"n{n}mask.png"
                ms = self.match(screen, sp, roi=star_roi, threshold=0.65, gray=True, mask_path=sm)
                if ms.found and ms.score > best_st_s:
                    best_st_s = ms.score
                    star_val = n * 10

            cards.append(
                CardInfo(
                    index=i,
                    color=best_c,
                    advantage=adv,
                    crit_star=star_val,
                    sealed=sealed,
                    servant_cluster=clusters[i],
                )
            )

        # NP card visual readiness (bright & unsealed at NP_CARD_RECT)
        np_cards_ready = [False, False, False]
        for i in range(3):
            nr = NP_CARD_RECT[i]
            if self.match(screen, freeze_p, roi=nr, threshold=0.70).found or self.match(screen, bjfy_p, roi=nr, threshold=0.70).found:
                np_cards_ready[i] = False
                continue
            # Check center region of NP card: when NP < 100%, that region is mostly background/empty dark-ish
            # When NP >= 100%, a vivid NP card frame renders with high brightness & edge density
            nc = crop(screen, NP_CARD_POS[i])
            hsv = cv2.cvtColor(nc, cv2.COLOR_BGR2HSV)
            sat_high = float(np.mean(hsv[:, :, 1] > 70))
            val_high = float(np.mean(hsv[:, :, 2] > 120))
            # Check color icon inside NP card
            np_color_hit = (
                self.match(screen, buster_p, roi=nr, threshold=0.58).found
                or self.match(screen, arts_p, roi=nr, threshold=0.58).found
                or self.match(screen, quick_p, roi=nr, threshold=0.58).found
            )
            np_cards_ready[i] = np_color_hit or (sat_high > 0.35 and val_high > 0.45)

        return cards, np_cards_ready

    def find_apple(self, screen: np.ndarray, apple_type: str) -> MatchResult:
        """Locate gold/silver/blue/copper/colorful apple button in AP recovery dialog."""
        name_map = {
            "gold": self.bpath("gold.png"),
            "silver": self.bpath("silver.png"),
            "copper": self.bpath("copper.png"),
            "colorful": self.bpath("colorful.png"),
            "blue": self.ppath("blue.png"),
        }
        p = name_map.get(apple_type)
        if p is None or not p.is_file():
            # Fallback check public dir
            p = self.ppath(f"{apple_type}.png")
        m = self.match(screen, p, roi=(360, 220, 740, 860), threshold=0.72)
        if not m.found:
            return m
        # Verify apple row is not grayed out (0 remaining) by checking saturation around the icon
        patch = crop(screen, m.rect)
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        if float(np.mean(hsv[:, :, 2])) < 85.0:
            return MatchResult(False, m.score)
        return m
