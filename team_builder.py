"""0-Token portrait-based scratch team builder for FGO Formation Restrictions ('编制限制').

When an FGO Interlude triggers a '编制限制' popup requiring building a team from scratch:
1. Dismisses the '编制限制' popup.
2. Detects restricted empty slots ('编队限制 ...') vs normal empty slots ('选择') vs chained
   locked slots ('限定1骑出击') vs already-filled slots.
3. For a restricted empty slot, taps the slot and ALWAYS picks the right option ('从助战中编队')
   on the '选择编队来源' popup, then selects the guest servant on the single-servant support screen
   (falling back to own roster only if the right support button is disabled).
4. Fills up to `fallback_team_count` (default 4) remaining empty slots (frontline first) by
   matching servant portraits from:
     - Custom images placed in `ai_interlude/fallback_servants/`, and/or
     - Servant names listed in `config.json` -> `gameplay.fallback_team_servants` (resolved via
       BBChannel's `assets/servantface/` icons and `servant_info_<server>.json` aliases),
     - Auto-seeded from BBChannel's `scripts_settings.json` frontline if both are empty,
     - Plus highest-level selectable fallback if fewer than 4 configured servants are available.
5. Clicks '决定' (if in team edit) and '开始任务' to launch the fight.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from config import APP_DIR, AppConfig
from device import BaseDevice
from vision import (
    BTN_ASSIST_FIRST,
    BTN_FORMATION_CLOSE,
    BTN_FORMATION_CONFIRM,
    BTN_SERVANT_SELECT_CLOSE,
    BTN_SOURCE_OWN,
    BTN_SOURCE_SUPPORT,
    BTN_START_BATTLE,
    BTN_TEAM_DECIDE,
    TEAM_SLOT_CLICK_POS,
    Scene,
    ServantGridCell,
    VisionEngine,
    analyze_team_slots,
    detect_formation_popup,
    extract_popup_servant_portrait,
    frame_diff_score,
    imread_unicode,
    inspect_servant_grid,
    source_select_own_enabled,
    source_select_support_enabled,
)

log = logging.getLogger("fgo_ai.team_builder")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PORTRAIT_MATCH_THRESHOLD = 0.66


@dataclass
class ServantTarget:
    """One desired servant represented by one or more portrait templates."""

    name: str
    templates: List[np.ndarray]
    is_bbc_face: bool = True


def _load_servant_alias_map(bbc_root: Path, server: str) -> Dict[str, str]:
    """Build lowercased alias -> canonical servant name map from BBChannel's servant_info_<server>.json."""
    alias_map: Dict[str, str] = {}
    info_path = bbc_root / f"servant_info_{server}.json"
    if not info_path.is_file():
        info_path = bbc_root / "servant_info_CH.json"
    if not info_path.is_file():
        return alias_map
    try:
        raw = json.loads(info_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for canonical, meta in raw.items():
                alias_map[canonical.lower()] = canonical
                if isinstance(meta, dict):
                    for alt in meta.get("other_name") or []:
                        if isinstance(alt, str) and alt.strip():
                            alias_map.setdefault(alt.strip().lower(), canonical)
    except Exception as e:
        log.debug("读取 servant_info JSON 失败 (%s): %s", info_path, e)
    return alias_map


def _list_bbc_servant_names(sface_dir: Path) -> Dict[str, List[Path]]:
    """Map canonical servant name -> sorted list of ascension face paths in assets/servantface/."""
    by_name: Dict[str, List[Path]] = {}
    if not sface_dir.is_dir():
        return by_name
    for p in sorted(sface_dir.glob("*.png")):
        stem = p.stem
        if "_" in stem:
            base, suffix = stem.rsplit("_", 1)
            if suffix.isdigit():
                by_name.setdefault(base, []).append(p)
                continue
        by_name.setdefault(stem, []).append(p)
    return by_name


def resolve_servant_templates_by_name(
    query: str,
    face_index: Dict[str, List[Path]],
    alias_map: Dict[str, str],
) -> Optional[ServantTarget]:
    """Resolve a servant name or alias to all its BBChannel assets/servantface portrait templates."""
    q = (query or "").strip()
    if not q:
        return None
    ql = q.lower()

    canonical: Optional[str] = None
    if q in face_index:
        canonical = q
    elif ql in alias_map and alias_map[ql] in face_index:
        canonical = alias_map[ql]
    else:
        for name in face_index:
            if name.lower() == ql:
                canonical = name
                break
        if canonical is None:
            # Substring fallback (prefer shortest canonical match, e.g. '尼基季奇' -> '多布雷尼娅·尼基季奇')
            matches = [n for n in face_index if ql in n.lower()]
            if matches:
                matches.sort(key=len)
                canonical = matches[0]

    if canonical is None:
        return None

    imgs: List[np.ndarray] = []
    for fp in face_index[canonical]:
        im = imread_unicode(fp)
        if im is not None:
            imgs.append(im)
    if not imgs:
        return None
    return ServantTarget(name=canonical, templates=imgs, is_bbc_face=True)


def _read_bbc_script_servants(cfg: AppConfig) -> List[str]:
    """Extract unique frontline/configured servant names from BBChannel's scripts_settings.json."""
    rel = (cfg.gameplay.bbc_script_path or "").strip()
    if not rel:
        return []
    p = Path(rel)
    if not p.is_absolute():
        p = (APP_DIR / p).resolve()
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if cfg.gameplay.bbc_script_page in data and isinstance(data[cfg.gameplay.bbc_script_page], dict):
            data = data[cfg.gameplay.bbc_script_page]
        out: List[str] = []
        for i in range(6):
            svt = data.get(f"servant_{i}_name")
            if isinstance(svt, str) and svt.strip() and svt.strip() not in out:
                out.append(svt.strip())
        return out
    except Exception:
        return []


def load_fallback_targets(cfg: AppConfig) -> List[ServantTarget]:
    """Load ordered fallback servants from custom image folder and/or config servant names.

    Priority order:
      1. Custom images in `gameplay.fallback_servants_dir` (top-level image = 1 servant;
         subfolder = multi-portrait templates for 1 servant).
      2. Servant names in `gameplay.fallback_team_servants` (matched via BBChannel's
         `assets/servantface/` and `servant_info_<server>.json`).
      3. If both (1) and (2) are empty, auto-seed from BBChannel's `scripts_settings.json`
         configured servants so the builder works out-of-the-box.
    """
    targets: List[ServantTarget] = []
    seen_names: Set[str] = set()

    # 1. Custom portrait images folder
    raw_dir = (cfg.gameplay.fallback_servants_dir or "").strip()
    if raw_dir:
        folder = Path(raw_dir)
        if not folder.is_absolute():
            folder = (APP_DIR / folder).resolve()
        if folder.is_dir():
            for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_file() and entry.suffix.lower() in IMAGE_EXTS:
                    im = imread_unicode(entry)
                    if im is not None:
                        label = entry.stem
                        is_bbc = im.shape[0] == 130 and im.shape[1] == 130
                        targets.append(ServantTarget(name=label, templates=[im], is_bbc_face=is_bbc))
                        seen_names.add(label.lower())
                elif entry.is_dir():
                    imgs: List[np.ndarray] = []
                    for sub in sorted(entry.iterdir(), key=lambda p: p.name.lower()):
                        if sub.is_file() and sub.suffix.lower() in IMAGE_EXTS:
                            im = imread_unicode(sub)
                            if im is not None:
                                imgs.append(im)
                    if imgs:
                        is_bbc = all(im.shape[0] == 130 and im.shape[1] == 130 for im in imgs)
                        targets.append(ServantTarget(name=entry.name, templates=imgs, is_bbc_face=is_bbc))
                        seen_names.add(entry.name.lower())

    # 2. Config servant names -> BBChannel assets/servantface/
    bbc_root = Path(cfg.bbc_root)
    sface_dir = cfg.assets_dir() / "servantface"
    configured_names = [str(x).strip() for x in (cfg.gameplay.fallback_team_servants or []) if str(x).strip()]

    need_seed = (not targets) and (not configured_names)
    if need_seed:
        configured_names = _read_bbc_script_servants(cfg)

    if configured_names and sface_dir.is_dir():
        face_index = _list_bbc_servant_names(sface_dir)
        alias_map = _load_servant_alias_map(bbc_root, cfg.gameplay.server)
        for q in configured_names:
            tgt = resolve_servant_templates_by_name(q, face_index, alias_map)
            if tgt is None:
                log.warning("⚠️ 未在 assets/servantface 中找到配置从者 %r，已跳过", q)
                continue
            if tgt.name.lower() in seen_names:
                continue
            targets.append(tgt)
            seen_names.add(tgt.name.lower())

    return targets


def score_target_on_cell(target: ServantTarget, cell: ServantGridCell) -> float:
    """Compute normalized correlation match score (0..1) of a ServantTarget against one grid cell."""
    best = -1.0
    crop138 = cell.crop_138
    ch, cw = crop138.shape[:2]

    for tmpl in target.templates:
        th, tw = tmpl.shape[:2]
        if target.is_bbc_face and th == 130 and tw == 130:
            # Exact calibrated inner face crop avoiding class icon, level text, and cost label
            sub = tmpl[24:108, 22:110]  # 84x88
            if ch >= sub.shape[0] and cw >= sub.shape[1]:
                s = float(np.max(cv2.matchTemplate(crop138, sub, cv2.TM_CCOEFF_NORMED)))
                if s > best:
                    best = s
        else:
            # Custom user image (arbitrary resolution / crop): test inner trim and full image across scales
            candidates = [tmpl]
            if th >= 64 and tw >= 64:
                candidates.append(tmpl[int(th * 0.14):int(th * 0.86), int(tw * 0.14):int(tw * 0.86)])
            for cand in candidates:
                kh, kw = cand.shape[:2]
                if kh < 16 or kw < 16:
                    continue
                for frac in (0.58, 0.72, 0.86):
                    scale = (min(ch, cw) * frac) / max(kh, kw)
                    nw = max(16, int(round(kw * scale)))
                    nh = max(16, int(round(kh * scale)))
                    if nh > ch or nw > cw:
                        continue
                    rt = cv2.resize(cand, (nw, nh), interpolation=cv2.INTER_AREA)
                    s = float(np.max(cv2.matchTemplate(crop138, rt, cv2.TM_CCOEFF_NORMED)))
                    if s > best:
                        best = s
    return best


def find_best_cell_for_target(
    target: ServantTarget,
    cells: Sequence[ServantGridCell],
    threshold: float = PORTRAIT_MATCH_THRESHOLD,
) -> Optional[Tuple[ServantGridCell, float]]:
    """Return the highest-scoring selectable grid cell for `target`, or None if below threshold."""
    best_cell: Optional[ServantGridCell] = None
    best_score = -1.0
    for cell in cells:
        if not cell.selectable:
            continue
        s = score_target_on_cell(target, cell)
        if s > best_score:
            best_score = s
            best_cell = cell
    if best_cell is not None and best_score >= threshold:
        return best_cell, best_score
    return None


def identify_servant_from_popup_portrait(
    popup_box: np.ndarray,
    sface_dir: Path,
    threshold: float = 0.72,
) -> Optional[ServantTarget]:
    """Identify the restricted servant from the '编制限制' popup portrait box using assets/servantface/."""
    if popup_box is None or not sface_dir.is_dir():
        return None
    face_index = _list_bbc_servant_names(sface_dir)
    if not face_index:
        return None

    best_name: Optional[str] = None
    best_score = -1.0
    # Scan ascensions _1/_2 first (fast pass), then remaining if needed
    for pass_suffixes in (("1", "2"), ("3", "4", "5", "6", "7")):
        for name, paths in face_index.items():
            for fp in paths:
                stem = fp.stem
                suf = stem.rsplit("_", 1)[1] if "_" in stem else "1"
                if suf not in pass_suffixes:
                    continue
                im = imread_unicode(fp)
                if im is None or im.shape[0] < 110 or im.shape[1] < 110:
                    continue
                sub = im[24:106, 22:108]
                if popup_box.shape[0] < sub.shape[0] or popup_box.shape[1] < sub.shape[1]:
                    continue
                s = float(np.max(cv2.matchTemplate(popup_box, sub, cv2.TM_CCOEFF_NORMED)))
                if s > best_score:
                    best_score = s
                    best_name = name
        if best_score >= 0.80:
            break

    if best_name is None or best_score < threshold:
        return None
    imgs = [im for fp in face_index[best_name] if (im := imread_unicode(fp)) is not None]
    if not imgs:
        return None
    log.info("🔍 [弹窗识别] 识别到限制从者: %s (相似度=%.3f)", best_name, best_score)
    return ServantTarget(name=best_name, templates=imgs, is_bbc_face=True)


class ScratchTeamBuilder:
    """0-Token state machine that builds a fresh team from scratch on '编制限制' quests."""

    def __init__(self, device: BaseDevice, vision: VisionEngine, cfg: AppConfig) -> None:
        self.device = device
        self.vision = vision
        self.cfg = cfg
        self.targets: List[ServantTarget] = []
        self._targets_loaded = False
        self.reset()

    def reset(self) -> None:
        self.active: bool = False
        self.phase: str = "idle"  # idle | filling_restricted | filling_restricted_support | filling_restricted_own | filling_fallback
        self.current_slot_1idx: int = 0
        self.picked_target_names: Set[str] = set()
        self.skipped_target_names: Set[str] = set()
        self.fallback_slots_filled: int = 0
        self.scroll_count: int = 0
        self.last_grid_screen: Optional[np.ndarray] = None
        self.popup_portrait_box: Optional[np.ndarray] = None
        self.restricted_target: Optional[ServantTarget] = None
        self._restricted_identified: bool = False
        self.steps_taken: int = 0
        self.start_attempts: int = 0
        self._unknown_streak: int = 0
        self._slot_attempts: Dict[int, int] = {}
        self._auto_pick_idx: int = 0
        self._last_team_empty_slots: Optional[List[int]] = None
        self._last_restricted_slot_1idx: int = 0
        self._used_support_for_restricted: bool = False
        self._force_own_for_restricted: bool = False
        self._need_retry_restricted_with_own: bool = False

    def _ensure_targets(self) -> None:
        if not self._targets_loaded:
            self.targets = load_fallback_targets(self.cfg)
            self._targets_loaded = True
            if self.targets:
                log.info(
                    "🧩 自动组队目标从者已加载 (%d 名): %s",
                    len(self.targets),
                    [t.name for t in self.targets],
                )
            else:
                log.info("🧩 未配置指定后备从者图像/名称，将自动选择列表顶部最高等级可用从者补齐空位。")

    def start(self) -> None:
        self.reset()
        self._ensure_targets()
        self.active = True

    def _remaining_targets(self) -> List[ServantTarget]:
        return [
            t for t in self.targets
            if t.name not in self.picked_target_names and t.name not in self.skipped_target_names
        ]

    def step(self, screen: np.ndarray, scene: Scene) -> str:
        """Execute one step of scratch-team construction.

        Returns:
          - "continue": action taken, keep driving ScratchTeamBuilder on next frame
          - "fallback_vlm": unexpected edge case or limit reached -> hand off to VLM formation resolver
        """
        if not self.active:
            self.start()
        self._ensure_targets()

        self.steps_taken += 1
        if self.steps_taken > 55:
            log.warning("⚠️ 自动组队步数达到上限 (%d)，转交 VLM 兜底处理。", self.steps_taken)
            return "fallback_vlm"

        # 1. Formation popups (编制限制 / 选择编队来源 / 先发成员不足)
        popup_kind = detect_formation_popup(screen, self.vision)
        if popup_kind != "none":
            self._unknown_streak = 0
            if popup_kind == "restriction_notice":
                if self.popup_portrait_box is None:
                    self.popup_portrait_box = extract_popup_servant_portrait(screen)
                # If tapping an empty fallback slot immediately triggered a restriction popup
                # (e.g. '可在持有从者中最多选择1骑进行编队' cap already reached), mark that slot
                # capped/unfillable immediately instead of tapping it repeatedly!
                if self.phase == "filling_fallback" and self.current_slot_1idx > 0:
                    log.info(
                        "⚠️ [自动组队] 点击空位 %d 号位触发『编成条件/编制限制』提示（已达人数上限）"
                        "-> 关闭弹窗并跳过该空位",
                        self.current_slot_1idx,
                    )
                    self._slot_attempts[self.current_slot_1idx] = 99
                    self.phase = "idle"
                    self.device.touch_rect(BTN_FORMATION_CLOSE, delay=0.9)
                    return "continue"
                # If we already picked a restricted slot from Support ('从助战中编队') and clicking Start
                # brought back a restriction popup (e.g. '要进行本关卡，请从持有从者中选择1骑进行编队'),
                # switch that restricted slot to own roster ('从持有从者中编队') instead of giving up!
                if (
                    self.start_attempts >= 1
                    and self._used_support_for_restricted
                    and not self._force_own_for_restricted
                    and self._last_restricted_slot_1idx > 0
                ):
                    log.info(
                        "🔄 [自动组队] 选助战后出击仍被『编成条件/编制限制』拦截（疑似要求必须选持有从者）"
                        "-> 关闭弹窗后改用左侧『从持有从者中编队』重选 %d 号位！",
                        self._last_restricted_slot_1idx,
                    )
                    self._force_own_for_restricted = True
                    self._need_retry_restricted_with_own = True
                    self.start_attempts = 0
                    self.device.touch_rect(BTN_FORMATION_CLOSE, delay=0.9)
                    return "continue"
                if self.start_attempts >= 2:
                    log.warning("⚠️ 已尝试补队并点击『开始任务』%d 次仍弹出『编制限制』，转交 VLM 处理。", self.start_attempts)
                    return "fallback_vlm"
                log.info("🛡️ [自动组队] 检测到『编制限制 / 编成条件』弹窗 -> 点击『关闭』")
                self.device.touch_rect(BTN_FORMATION_CLOSE, delay=0.9)
                return "continue"

            if popup_kind == "source_select":
                # If a previous Start attempt proved this quest mandates an OWNED servant ('请从持有从者中选择1骑'),
                # choose LEFT ('从持有从者中编队') now!
                if self._force_own_for_restricted and source_select_own_enabled(screen):
                    log.info("🛡️ [自动组队] 按关卡持有从者要求 -> 选择左侧『从持有从者中编队』")
                    self.phase = "filling_restricted_own"
                    self._need_retry_restricted_with_own = False
                    self.scroll_count = 0
                    self.last_grid_screen = None
                    self.device.touch_rect(BTN_SOURCE_OWN, delay=1.0)
                    return "continue"
                # Default user preference: ALWAYS prefer the RIGHT option ('从助战中编队')!
                if source_select_support_enabled(screen):
                    log.info("🛡️ [自动组队] 检测到『选择编队来源』弹窗 -> 选择右侧『从助战中编队』")
                    self.phase = "filling_restricted_support"
                    self._used_support_for_restricted = True
                    self.device.touch_rect(BTN_SOURCE_SUPPORT, delay=1.0)
                    return "continue"
                if source_select_own_enabled(screen):
                    log.info("🛡️ [自动组队] 右侧『从助战中编队』不可用 -> 回退选择左侧『从持有从者中编队』")
                    self.phase = "filling_restricted_own"
                    self.scroll_count = 0
                    self.last_grid_screen = None
                    self.device.touch_rect(BTN_SOURCE_OWN, delay=1.0)
                    return "continue"
                log.warning("⚠️ 『选择编队来源』两个按钮均不可用，转交 VLM 处理。")
                return "fallback_vlm"

            if popup_kind == "insufficient_frontline":
                log.info("🛡️ [自动组队] 检测到『先发成员不足』弹窗 -> 点击『确定』前往补齐队伍")
                self.device.touch_rect(BTN_FORMATION_CONFIRM, delay=0.9)
                return "continue"

        # 2. Restricted Support Select screen (after choosing right option '从助战中编队' or unowned restricted slot)
        if scene == Scene.ASSIST_SELECT:
            self._unknown_streak = 0
            log.info("🎯 [自动组队] 进入限制从者『助战选择』界面 -> 直接选择首个客将/助战从者")
            self.device.touch_rect(BTN_ASSIST_FIRST, delay=1.1)
            self.phase = "idle"
            self.scroll_count = 0
            self.last_grid_screen = None
            return "continue"

        # 3. Servant Selection Grid ('从者选择')
        if self.vision.is_servant_select_screen(screen):
            self._unknown_streak = 0
            return self._handle_servant_select_grid(screen)

        # 4. Team Confirm / Team Edit screen ('队伍确认' / '队伍编制')
        if scene == Scene.TEAM_CONFIRM or self.vision.is_team_edit_screen(screen):
            self._unknown_streak = 0
            return self._handle_team_screen(screen)

        # 5. Transition / unrecognized screen (e.g., fade, battle intro after clicking '开始任务', or filter modal)
        self._unknown_streak += 1
        max_unknown = 12 if self.start_attempts > 0 else 3
        if self._unknown_streak >= max_unknown:
            log.warning("⚠️ 自动组队遇到未预期界面 (scene=%s, streak=%d)，转交 VLM 处理。", scene.value, self._unknown_streak)
            return "fallback_vlm"
        if self.start_attempts > 0:
            time.sleep(0.45)
        return "continue"

    def _handle_team_screen(self, screen: np.ndarray) -> str:
        slots = analyze_team_slots(screen)
        log.info(
            "🧩 [自动组队] 槽位状态: %s",
            " ".join(f"{i + 1}:{s}" for i, s in enumerate(slots)),
        )

        # Detect if our previous fallback pick actually filled the slot
        empty_slots = [i + 1 for i, s in enumerate(slots) if s == "empty"]
        if self.phase == "picked_fallback":
            if (
                self._last_team_empty_slots is None
                or (
                    self.current_slot_1idx in self._last_team_empty_slots
                    and self.current_slot_1idx not in empty_slots
                )
            ):
                self.fallback_slots_filled += 1
        self._last_team_empty_slots = empty_slots
        self.phase = "idle"

        # If every slot is already filled/locked and we haven't edited anything yet on a blocked screen,
        # no local slot action can fix it -> fall back to VLM immediately.
        if (
            self.steps_taken == 1
            and not any(s in ("restricted_empty", "empty") for s in slots)
            and not self.vision.is_team_edit_screen(screen)
        ):
            return "fallback_vlm"

        # Priority 1: Fill any 'restricted_empty' slot first!
        restricted_slots = [i + 1 for i, s in enumerate(slots) if s == "restricted_empty"]
        if restricted_slots:
            s_idx = restricted_slots[0]
            tries = self._slot_attempts.get(s_idx, 0) + 1
            if tries > 4:
                log.warning("⚠️ 限制空位 %d 号位多次尝试仍未填上，转交 VLM 处理。", s_idx)
                return "fallback_vlm"
            self._slot_attempts[s_idx] = tries
            self.current_slot_1idx = s_idx
            self._last_restricted_slot_1idx = s_idx
            self.phase = "filling_restricted"
            self.scroll_count = 0
            self.last_grid_screen = None
            px, py = TEAM_SLOT_CLICK_POS[s_idx - 1]
            log.info("🎯 [自动组队] 点击『编队限制』空位 %d 号位 (%d, %d)", s_idx, px, py)
            self.device.touch(px, py, delay=1.0)
            return "continue"

        # Priority 1b: Re-click a previously support-filled restricted slot when FGO required an OWNED servant!
        if self._need_retry_restricted_with_own and self._last_restricted_slot_1idx > 0:
            s_idx = self._last_restricted_slot_1idx
            self._need_retry_restricted_with_own = False
            self.current_slot_1idx = s_idx
            self.phase = "filling_restricted"
            self.scroll_count = 0
            self.last_grid_screen = None
            px, py = TEAM_SLOT_CLICK_POS[s_idx - 1]
            log.info("🔄 [自动组队] 重新点击 %d 号位 (%d, %d) 改选持有从者", s_idx, px, py)
            self.device.touch(px, py, delay=1.0)
            return "continue"

        # Priority 2: Fill normal 'empty' slots up to `fallback_team_count` (default 4), frontline first!
        # Also ALWAYS fill any empty frontline slot (1..3) so FGO allows starting the quest.
        target_count = max(0, int(self.cfg.gameplay.fallback_team_count))
        frontline_empty = [s for s in empty_slots if s <= 3]
        need_more = bool(frontline_empty) or (self.fallback_slots_filled < target_count and bool(empty_slots))

        if need_more and empty_slots:
            # Choose first empty slot that hasn't hit per-slot retry cap (e.g. cost cap)
            next_slot: Optional[int] = None
            for cand in empty_slots:
                if self._slot_attempts.get(cand, 0) < 3:
                    next_slot = cand
                    break

            if next_slot is not None:
                self._slot_attempts[next_slot] = self._slot_attempts.get(next_slot, 0) + 1
                self.current_slot_1idx = next_slot
                self.phase = "filling_fallback"
                self.scroll_count = 0
                self.last_grid_screen = None
                px, py = TEAM_SLOT_CLICK_POS[next_slot - 1]
                log.info(
                    "🧩 [自动组队] 已补 %d/%d 名从者 -> 点击空位 %d 号位 (%d, %d)",
                    self.fallback_slots_filled,
                    target_count,
                    next_slot,
                    px,
                    py,
                )
                self.device.touch(px, py, delay=1.0)
                return "continue"

        # Priority 3: Team is ready! Click '决定' (if in 队伍编制) or '开始任务' (if in 队伍确认)
        if self.vision.is_team_edit_screen(screen):
            log.info("✅ [自动组队] 队伍编制完成 -> 点击右下角『决定』")
            self.device.touch_rect(BTN_TEAM_DECIDE, delay=1.0)
            return "continue"

        self.start_attempts += 1
        if self.start_attempts > 2:
            log.warning("⚠️ 点击『开始任务』%d 次仍未进入战斗，转交 VLM 处理。", self.start_attempts)
            return "fallback_vlm"
        log.info("✅ [自动组队] 组队完成（已补 %d 名从者）-> 点击『开始任务』出击！", self.fallback_slots_filled)
        self.device.touch_rect(BTN_START_BATTLE, delay=1.3)
        return "continue"

    def _handle_servant_select_grid(self, screen: np.ndarray) -> str:
        cells = inspect_servant_grid(screen)
        selectable = [c for c in cells if c.selectable]
        dimmed_count = len(cells) - len(selectable)

        # Case A: Filling a restricted slot from own roster (or unexpected dimmed list outside fallback mode)
        is_restricted_grid = (
            self.phase == "filling_restricted_own"
            or (self.phase != "filling_fallback" and len(selectable) <= 4 and dimmed_count >= 12)
        )
        if is_restricted_grid:
            if selectable:
                chosen = selectable[0]
                score_note = "唯一高亮可选"
                if len(selectable) > 1 and self.popup_portrait_box is not None:
                    if not self._restricted_identified:
                        self._restricted_identified = True
                        self.restricted_target = identify_servant_from_popup_portrait(
                            self.popup_portrait_box, self.cfg.assets_dir() / "servantface"
                        )
                    if self.restricted_target is not None:
                        hit = find_best_cell_for_target(self.restricted_target, selectable, threshold=0.62)
                        if hit is not None:
                            chosen, sc = hit
                            score_note = f"匹配 {self.restricted_target.name} ({sc:.3f})"
                log.info(
                    "🎯 [自动组队] 限制从者列表选中 R%dC%d %s (%s)",
                    chosen.row + 1, chosen.col + 1, chosen.center, score_note,
                )
                self.device.touch(chosen.center[0], chosen.center[1], delay=1.0)
                self.phase = "idle"
                self.scroll_count = 0
                self.last_grid_screen = None
                return "continue"

            # All cards on this page are dimmed -> scroll down to find the bright restricted servant
            if self._reached_list_bottom(screen) or self.scroll_count >= 10:
                log.warning("⚠️ 限制从者列表滑到底未找到可用从者 -> 点击『关闭』")
                self.device.touch_rect(BTN_SERVANT_SELECT_CLOSE, delay=0.9)
                return "fallback_vlm"
            self._scroll_grid_down(screen, "查找高亮可选的限制从者")
            return "continue"

        # Case A2: Fallback slot hit a quest cap (e.g. '最多选择1骑' already met) or tight class/trait filter
        if self.phase == "filling_fallback" and dimmed_count >= 12:
            if not selectable:
                if self._reached_list_bottom(screen) or self.scroll_count >= 2:
                    log.info(
                        "⚠️ [自动组队] 空位 %d 号位无可选从者（已达关卡人数上限或 COST 限制）-> 跳过该空位并关闭列表",
                        self.current_slot_1idx,
                    )
                    if self.current_slot_1idx > 0:
                        self._slot_attempts[self.current_slot_1idx] = 99
                    self.scroll_count = 0
                    self.last_grid_screen = None
                    self.phase = "idle"
                    self.device.touch_rect(BTN_SERVANT_SELECT_CLOSE, delay=0.9)
                    return "continue"
                self._scroll_grid_down(screen, "检查是否存在可选从者")
                return "continue"
            # Subset of cards are selectable (e.g. class/trait restriction): check ALL remaining configured targets
            # on the bright cards first; otherwise pick the highest-level bright card directly.
            for cand_tgt in self._remaining_targets():
                hit = find_best_cell_for_target(cand_tgt, selectable, threshold=PORTRAIT_MATCH_THRESHOLD)
                if hit is not None:
                    cell, score = hit
                    log.info(
                        "🎯 [受限肖像匹配] 在 R%dC%d 找到符合条件的配置从者 [%s] (相似度=%.3f) -> 填入 %d 号位",
                        cell.row + 1, cell.col + 1, cand_tgt.name, score, self.current_slot_1idx,
                    )
                    self.picked_target_names.add(cand_tgt.name)
                    self.device.touch(cell.center[0], cell.center[1], delay=1.0)
                    self.phase = "picked_fallback"
                    self.scroll_count = 0
                    self.last_grid_screen = None
                    return "continue"
            chosen = selectable[0]
            log.info(
                "🧩 [受限补位] 当前筛选下配置从者均不可用，选用最高练度可选从者 R%dC%d %s -> 填入 %d 号位",
                chosen.row + 1, chosen.col + 1, chosen.center, self.current_slot_1idx,
            )
            self.device.touch(chosen.center[0], chosen.center[1], delay=1.0)
            self.phase = "picked_fallback"
            self.scroll_count = 0
            self.last_grid_screen = None
            return "continue"

        # Case B: Filling a normal empty slot using configured servant portraits!
        remaining = self._remaining_targets()
        if remaining:
            wanted = remaining[0]
            hit = find_best_cell_for_target(wanted, cells, threshold=PORTRAIT_MATCH_THRESHOLD)
            if hit is not None:
                cell, score = hit
                log.info(
                    "🎯 [肖像匹配] 在 R%dC%d 找到配置从者 [%s] (相似度=%.3f) -> 填入 %d 号位",
                    cell.row + 1, cell.col + 1, wanted.name, score, self.current_slot_1idx,
                )
                self.picked_target_names.add(wanted.name)
                self.device.touch(cell.center[0], cell.center[1], delay=1.0)
                self.phase = "picked_fallback"
                self.scroll_count = 0
                self.last_grid_screen = None
                return "continue"

            # Not on this page -> scroll down or skip if we hit the bottom
            if self._reached_list_bottom(screen) or self.scroll_count >= 10:
                log.warning(
                    "⚠️ 列表滑到底未找到配置从者 [%s]（可能未持有/已在队伍/COST不足），跳过并重置列表查找下一位",
                    wanted.name,
                )
                self.skipped_target_names.add(wanted.name)
                self.scroll_count = 0
                self.last_grid_screen = None
                # Close servant select so re-opening the slot resets scroll back to top!
                self.device.touch_rect(BTN_SERVANT_SELECT_CLOSE, delay=0.9)
                self.phase = "idle"
                return "continue"

            self._scroll_grid_down(screen, f"寻找配置从者 [{wanted.name}]")
            return "continue"

        # Case C: No configured targets remaining (user provided <4 or some unavailable) -> pick top selectable card!
        if selectable:
            idx = self._auto_pick_idx % len(selectable)
            chosen = selectable[idx]
            self._auto_pick_idx += 1
            log.info(
                "🧩 [自动补位] 选用列表高练度可用从者 R%dC%d %s -> 填入 %d 号位",
                chosen.row + 1, chosen.col + 1, chosen.center, self.current_slot_1idx,
            )
            self.device.touch(chosen.center[0], chosen.center[1], delay=1.0)
            self.phase = "picked_fallback"
            self.scroll_count = 0
            self.last_grid_screen = None
            return "continue"

        log.warning("⚠️ 从者选择界面未检测到可用从者（可能 COST 已满）-> 点击『关闭』")
        self.device.touch_rect(BTN_SERVANT_SELECT_CLOSE, delay=0.9)
        self.phase = "idle"
        return "continue"

    def _reached_list_bottom(self, screen: np.ndarray) -> bool:
        if self.last_grid_screen is None:
            return False
        diff = frame_diff_score(self.last_grid_screen[260:980, 120:1820], screen[260:980, 120:1820])
        return diff < 2.2

    def _scroll_grid_down(self, screen: np.ndarray, reason: str) -> None:
        self.last_grid_screen = screen
        self.scroll_count += 1
        log.info("📜 [自动组队] 向下滑动从者列表 (第 %d 次): %s", self.scroll_count, reason)
        self.device.swipe(960, 820, 960, 320, duration_ms=450, delay=0.7)
