"""Adaptive battle engine (locked-NPC-proof) and Interlude farming state machine."""
from __future__ import annotations

import itertools
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ai_agent import FGOAIAgent
from config import APP_DIR, AppConfig
from device import BaseDevice
from guide_lookup import MooncellGuideClient
from team_builder import ScratchTeamBuilder
from vision import (
    BTN_APPLE_CLOSE,
    BTN_APPLE_DECIDE,
    BTN_ASSIST_FIRST,
    BTN_ATTACK,
    BTN_BACK,
    BTN_DECLINE_FRIEND,
    BTN_MODAL_EXIT,
    BTN_NEXT,
    BTN_RECONNECT,
    BTN_RUN_AGAIN,
    BTN_RUN_AGAIN_CLOSE,
    BTN_SERVANT_SELECT_CLOSE,
    BTN_SKIP_ANIM,
    BTN_SKIP_STORY,
    BTN_SKIP_YES,
    BTN_START_BATTLE,
    COMMAND_CARD_POS,
    ENEMY_POS,
    MASTER_SKILL_BTN,
    MASTER_SKILL_POS,
    MODAL_2OPT_POS,
    NP_CARD_POS,
    SKILL_POS,
    SKILL_TARGET_POS1,
    SKILL_TARGET_POS2,
    SKILL_TARGET_POS3,
    BattleState,
    CardInfo,
    Scene,
    VisionEngine,
    analyze_team_slots,
    classify_stage_top_quest,
    frame_diff_score,
)

# Order-change (换人) 6-slot coordinates in 1920x1080 + confirm button (from FGObattle.py)
EXCHANGE_POS: List[Tuple[int, int, int, int]] = [
    (110 + 300 * i, 415, 310 + 300 * i, 640) for i in range(6)
]
BTN_DO_EXCHANGE = (770, 895, 1150, 975)

log = logging.getLogger("fgo_ai.engine")


def load_bbc_script(cfg: AppConfig) -> Optional[Dict[str, Any]]:
    """Load BBChannel's native scripts_settings.json (page0) or settings/*.json battle sequence."""
    rel = (cfg.gameplay.bbc_script_path or "").strip()
    if not rel:
        return None
    p = Path(rel)
    if not p.is_absolute():
        p = (APP_DIR / p).resolve()
    if not p.is_file():
        log.warning("未找到指定的 BBC 轴文件: %s（将仅使用自适应机刷）", p)
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if cfg.gameplay.bbc_script_page in data and isinstance(data[cfg.gameplay.bbc_script_page], dict):
            data = data[cfg.gameplay.bbc_script_page]
        if any(k.startswith("round") and k.endswith("_skill") for k in data):
            svts = [data.get(f"servant_{i}_name") for i in range(3)]
            log.info("已加载 BBC 机刷轴: %s (前排配置: %s)", p.name, svts)
            return data
    except Exception as e:
        log.warning("解析 BBC 轴文件失败 (%s): %s", p, e)
    return None


COLOR_PRIORITY = {"Q": 0, "A": 1, "B": 2, "?": 3}


def pick_best_command_cards(
    cards: Sequence[CardInfo],
    count: int,
    prefer_color: str = "AUTO",
) -> List[int]:
    """Choose `count` command card indices (0..4) in strict Green (Q) -> Blue (A) -> Red (B) order.

    Within the same card color, prefers class advantage (weak > neutral > resist) and higher crit stars.
    Unsealed cards are always preferred over sealed cards.
    """
    if count <= 0:
        return []
    usable = [c for c in cards if not c.sealed]
    if len(usable) < count:
        usable = list(cards)
    if len(usable) <= count:
        ordered = sorted(
            usable,
            key=lambda c: (COLOR_PRIORITY.get(c.color, 3), -c.advantage, -c.crit_star, c.index),
        )
        return [c.index for c in ordered]

    ordered = sorted(
        usable,
        key=lambda c: (COLOR_PRIORITY.get(c.color, 3), -c.advantage, -c.crit_star, c.index),
    )
    return [c.index for c in ordered[:count]]


class AdaptiveBattleEngine:
    """Hybrid combat engine: runs BBChannel's native scripted 3T sequence when applicable (0 Token),
    and seamlessly falls back to locked-NPC-proof adaptive machine farming when locked/solo/out-of-script."""

    def __init__(self, device: BaseDevice, vision: VisionEngine, ai: FGOAIAgent, cfg: AppConfig) -> None:
        self.device = device
        self.vision = vision
        self.ai = ai
        self.cfg = cfg
        self.bbc_script: Optional[Dict[str, Any]] = load_bbc_script(cfg)
        self.turn_count = 0
        self.last_wave = 0
        self.wave_turn = 0  # 0-indexed turn within current wave (matches BBC's roundX_turnY)
        self._bbc_fallback = False
        self._master_used: List[bool] = [False, False, False]
        self._battle_history: List[str] = []
        self.tactical_guide_brief: str = ""
        self.tactical_quest_name: str = ""

    def reset_battle(self) -> None:
        self.turn_count = 0
        self.last_wave = 0
        self.wave_turn = 0
        self._bbc_fallback = False
        self._master_used = [False, False, False]
        self._battle_history.clear()

    def activate_tactical_mode(self, quest_name: str, guide_brief: str) -> None:
        """Enable Turn-1 VLM Tactical AI powered by a Mooncell walkthrough for a high-difficulty retry."""
        self.tactical_quest_name = quest_name or "高难幕间"
        self.tactical_guide_brief = guide_brief.strip()
        log.warning("🧠 已为高难关卡 [%s] 启用攻略驱动的 AI 逐回合战术接管！", self.tactical_quest_name)
        if self.tactical_guide_brief:
            log.info("📋 战术攻略要点:\n%s", self.tactical_guide_brief)

    def clear_tactical_mode(self) -> None:
        if self.tactical_guide_brief:
            log.info("🏆 高难关卡 [%s] 战术接管结束，恢复 0 Token 常规机刷模式。", self.tactical_quest_name)
        self.tactical_guide_brief = ""
        self.tactical_quest_name = ""

    def _choose_target_slot(self, alive: Sequence[bool], np_values: Sequence[int], preferred_slot: Optional[int] = None) -> int:
        """Pick an alive frontline slot (1..3) to receive a single-target buff/charge."""
        alive_slots = [i + 1 for i, ok in enumerate(alive) if ok]
        if not alive_slots:
            return 1
        if preferred_slot in alive_slots:
            return preferred_slot
        # Prefer configured DPS slots whose NP < 100% first, then any configured DPS slot
        for s in self.cfg.gameplay.prefer_dps_slots:
            if s in alive_slots and np_values[s - 1] < 100:
                return s
        for s in self.cfg.gameplay.prefer_dps_slots:
            if s in alive_slots:
                return s
        return alive_slots[0]

    def _target_rect_for_slot(self, slot_1_to_3: int, alive: Sequence[bool]) -> Tuple[int, int, int, int]:
        """Map logical slot (1..3) to the correct target modal button depending on alive count."""
        alive_slots = [i + 1 for i, ok in enumerate(alive) if ok]
        n = len(alive_slots)
        try:
            pos_idx = alive_slots.index(slot_1_to_3)
        except ValueError:
            pos_idx = 0
        if n == 1:
            return SKILL_TARGET_POS1[0]
        if n == 2:
            return SKILL_TARGET_POS2[min(pos_idx, 1)]
        return SKILL_TARGET_POS3[min(slot_1_to_3 - 1, 2)]

    def _wait_attack_ready(self, timeout: float = 5.5) -> Optional[np.ndarray]:
        t0 = time.time()
        while time.time() - t0 < timeout:
            scr = self.device.snapshot()
            scene, _ = self.vision.detect_scene(scr)
            if scene == Scene.BATTLE_MAIN:
                return scr
            if scene != Scene.UNKNOWN:
                return None
            # Tap safe empty area to accelerate skill animation
            self.device.touch(BTN_SKIP_ANIM[0], BTN_SKIP_ANIM[1], delay=0.14)
        return None

    def _wait_skill_anim_start(self, max_wait: float = 0.55) -> Optional[np.ndarray]:
        """Wait briefly after tapping a skill/target so fast 17ms MuMu IPC doesn't outrun FGO's UI transition."""
        t0 = time.time()
        last_scr: Optional[np.ndarray] = None
        while time.time() - t0 < max_wait:
            last_scr = self.device.snapshot()
            if self.vision.has_skill_not_available(last_scr).found:
                return last_scr
            if self.vision.has_modal_close_x(last_scr).found:
                return last_scr
            sc, _ = self.vision.detect_scene(last_scr)
            if sc != Scene.BATTLE_MAIN:
                # Attack button disappeared -> skill cast animation genuinely started!
                return last_scr
            time.sleep(0.08)
        return last_scr

    def _cast_single_skill(
        self,
        skill_idx_1_to_9: int,
        alive: Sequence[bool],
        np_values: Sequence[int],
        explicit_target: Optional[int] = None,
    ) -> bool:
        """Click a skill and self-adaptively handle target-selection or multi-option modals!"""
        idx = skill_idx_1_to_9 - 1
        if idx < 0 or idx >= 9:
            return False

        log.info("施放技能 #%d (slot=%d%s)", skill_idx_1_to_9, idx // 3 + 1, f", target={explicit_target}" if explicit_target else "")
        self.device.touch_rect(SKILL_POS[idx], delay=0.28)

        scr = self._wait_skill_anim_start(max_wait=0.55)
        if scr is None:
            scr = self.device.snapshot()

        # Case 1: Skill unavailable notice (e.g., already full HP / condition unmet)
        if self.vision.has_skill_not_available(scr).found:
            log.info("技能 #%d 提示不可用，关闭弹窗", skill_idx_1_to_9)
            self.device.touch_rect((860, 810, 1060, 880), delay=0.22)
            return False

        # Case 2: Target selection modal or special multi-option modal appeared (close X visible)
        mx = self.vision.has_modal_close_x(scr)
        if mx.found:
            target_slot = self._choose_target_slot(alive, np_values, preferred_slot=explicit_target)
            target_rect = self._target_rect_for_slot(target_slot, alive)
            log.info("检测到技能目标/选项弹窗 -> 选择目标 %d 号位", target_slot)
            self.device.touch_rect(target_rect, delay=0.28)

            # Wait briefly for either animation start or rare 2-level special skill modal
            scr2 = self._wait_skill_anim_start(max_wait=0.45)
            if scr2 is not None and self.vision.has_modal_close_x(scr2).found:
                log.info("检测到二级特殊技能选项 -> 选择默认选项 1")
                self.device.touch_rect(MODAL_2OPT_POS[0], delay=0.25)
                scr3 = self.device.snapshot()
                mx3 = self.vision.has_modal_close_x(scr3)
                if mx3.found:
                    log.warning("弹窗仍未关闭，点击关闭按钮避免卡死")
                    self.device.touch(mx3.center[0], mx3.center[1], delay=0.20)
                    return False

        self._wait_attack_ready(timeout=5.5)
        return True

    def _cast_master_skills(self, state: BattleState) -> None:
        if not self.cfg.gameplay.use_master_skills:
            return
        if self.cfg.gameplay.master_skill_final_wave_only and state.wave < state.total_waves and self.turn_count < 3:
            return
        # Only cast Master Skill 1 & 2 (skip Skill 3 to avoid accidentally opening Order-Change swap modal)
        for m_idx in (0, 1):
            if self._master_used[m_idx]:
                continue
            self.device.touch_rect(MASTER_SKILL_BTN, delay=0.45)
            self.device.touch_rect(MASTER_SKILL_POS[m_idx], delay=0.45)
            scr = self.device.snapshot()
            mx = self.vision.has_modal_close_x(scr)
            if mx.found:
                target_slot = self._choose_target_slot(state.alive, state.np_values)
                self.device.touch_rect(self._target_rect_for_slot(target_slot, state.alive), delay=0.45)
                scr2 = self.device.snapshot()
                mx2 = self.vision.has_modal_close_x(scr2)
                if mx2.found:
                    self.device.touch(mx2.center[0], mx2.center[1], delay=0.3)
            self._master_used[m_idx] = True
            if self._wait_attack_ready(timeout=4.5) is None:
                break

    def _cast_master_skill_bbc(self, skill_10_to_12: int, args: Sequence[int], state: BattleState) -> None:
        """Execute a BBC-scripted master skill (10/11/12, including order-change [12, front, back])."""
        m_idx = skill_10_to_12 - 10
        if m_idx < 0 or m_idx > 2:
            return
        log.info("[BBC轴] 施放御主技能 #%d (args=%s)", skill_10_to_12, list(args))
        self.device.touch_rect(MASTER_SKILL_BTN, delay=0.45)
        self.device.touch_rect(MASTER_SKILL_POS[m_idx], delay=0.45)
        scr = self.device.snapshot()
        mx = self.vision.has_modal_close_x(scr)
        if mx.found:
            if len(args) >= 2 and m_idx == 2:
                # Order-change [12, front_1..3, back_4..6]
                s1, s2 = int(args[0]) - 1, int(args[1]) - 1
                if 0 <= s1 < 6 and 0 <= s2 < 6:
                    self.device.touch_rect(EXCHANGE_POS[s1], delay=0.35)
                    self.device.touch_rect(EXCHANGE_POS[s2], delay=0.35)
                    self.device.touch_rect(BTN_DO_EXCHANGE, delay=0.6)
            else:
                tgt = int(args[0]) if len(args) >= 1 and args[0] in (1, 2, 3) else None
                target_slot = self._choose_target_slot(state.alive, state.np_values, preferred_slot=tgt)
                self.device.touch_rect(self._target_rect_for_slot(target_slot, state.alive), delay=0.45)
                scr2 = self.device.snapshot()
                mx2 = self.vision.has_modal_close_x(scr2)
                if mx2.found:
                    self.device.touch(mx2.center[0], mx2.center[1], delay=0.3)
        self._master_used[m_idx] = True
        self._wait_attack_ready(timeout=5.5)

    def _run_bbc_turn_skills(self, state: BattleState) -> Tuple[bool, Optional[List[int]]]:
        """Try executing BBC's scripted round{wave}_turn{wave_turn}_skill & _np.

        Returns (used_bbc_script, scripted_np_slots).
        Automatically falls back to adaptive mode if locked solo (<3 servants) or out of script turns.
        """
        if not self.bbc_script or self._bbc_fallback:
            return False, None
        # Solo / 2-servant locked interludes (e.g. Ashwatthama solo) cannot use a 3-servant BBC script
        if sum(1 for a in state.alive if a) < 3:
            log.info("检测到场上不足 3 人（疑似单挑/特殊幕间），跳过 BBC 轴切换自适应机刷")
            self._bbc_fallback = True
            return False, None

        # Map wave to BBC round (if total_waves < 3 and we're on final wave, map to round3 if round2 is empty)
        r = min(state.wave, 3)
        key_sk = f"round{r}_turn{self.wave_turn}_skill"
        key_np = f"round{r}_turn{self.wave_turn}_np"
        if key_sk not in self.bbc_script and key_np not in self.bbc_script:
            log.info("超出 BBC 轴设定波次/回合 (%s)，切换自适应机刷补刀", key_sk)
            self._bbc_fallback = True
            return False, None

        skill_seq = self.bbc_script.get(key_sk) or []
        np_seq = [int(x) for x in (self.bbc_script.get(key_np) or []) if isinstance(x, int) and 1 <= x <= 3]
        log.info("[BBC机刷轴] 执行 %s: skills=%s, np=%s", key_sk, skill_seq, np_seq)

        for item in skill_seq:
            if isinstance(item, list):
                if not item or isinstance(item[0], str):
                    # Skip ["Start", ...] / ["End"] / special string markers
                    continue
                sk = int(item[0])
                extra_args = [int(a) for a in item[1:] if isinstance(a, int)]
            elif isinstance(item, int):
                sk = item
                extra_args = []
            else:
                continue

            if sk < 0 and -3 <= sk <= -1:
                ex, ey = ENEMY_POS[abs(sk) - 1]
                self.device.touch(ex, ey, delay=0.25)
            elif 1 <= sk <= 9:
                if state.skills_ready[sk - 1]:
                    tgt = extra_args[0] if extra_args and extra_args[0] in (1, 2, 3) else None
                    self._cast_single_skill(sk, state.alive, state.np_values, explicit_target=tgt)
            elif 10 <= sk <= 12:
                self._cast_master_skill_bbc(sk, extra_args, state)

        # Verify if scripted NP servants actually reached >= 100% NP; if not (e.g., locked NPC replaced charger!),
        # seamlessly fall back to adaptive skill casting so we don't waste the turn!
        scr_check = self.device.snapshot()
        if self.vision.detect_scene(scr_check)[0] == Scene.BATTLE_MAIN:
            st_after = self.vision.perceive_battle_main(scr_check)
            if np_seq and any(st_after.np_values[s - 1] < 100 for s in np_seq):
                log.info("BBC 轴施放后目标打手 NP=%s 未满（疑似助战被锁 NPC 替换），自动补放剩余可用技能", st_after.np_values)
                self._bbc_fallback = True
                return False, None

        return True, np_seq

    def execute_battle_turn(self, screen: np.ndarray) -> None:
        """Run one complete turn from BATTLE_MAIN through Attack & Card Selection.

        Two-tier strategy:
        1. If the fight matches BBChannel's native 3T script (3 alive + inside scripted wave/turn + not high-diff retry),
           run the exact BBC script at 0 Token with synced animation timing.
        2. Whenever BBC script does NOT apply (solo, locked NPC breaking the script, formation-restricted team,
           extra boss/cleanup turns, or high-diff Mooncell retry), engage intelligent VLM tactical analysis
           so skills, targets, survival cooldowns, and NP chains follow real FGO combat logic!
        """
        self.turn_count += 1
        cur_screen = screen
        state = self.vision.perceive_battle_main(cur_screen)
        if state.wave != self.last_wave:
            self.last_wave = state.wave
            self.wave_turn = 0
        else:
            self.wave_turn += 1
        log.info("===== 战斗第 %d 回合 | 波次 %d/%d (面内T%d) | 存活=%s | NP=%s | 就绪技能=%s =====",
                 self.turn_count, state.wave, state.total_waves, self.wave_turn + 1,
                 state.alive, state.np_values,
                 [i + 1 for i, ok in enumerate(state.skills_ready) if ok])

        ai_plan: Optional[dict] = None
        scripted_nps: Optional[List[int]] = None
        used_bbc = False
        use_tactical_ai = bool(self.tactical_guide_brief)
        force_ai_turn = self.cfg.ai.battle_ai_from_turn > 0 and self.turn_count >= self.cfg.ai.battle_ai_from_turn

        # Tier 1: Try BBChannel native script first when applicable (0 Token)
        if not use_tactical_ai and not force_ai_turn:
            used_bbc, scripted_nps = self._run_bbc_turn_skills(state)
            if not used_bbc:
                # Refresh screen/state after partial BBC check before handing to AI/fallback
                refreshed = self._wait_attack_ready(timeout=4.5)
                if refreshed is not None:
                    cur_screen = refreshed
                    state = self.vision.perceive_battle_main(cur_screen)

        # Tier 2: Intelligent AI Battle Analysis whenever BBC script didn't handle this turn
        if not used_bbc:
            want_ai = self.ai.is_ready and (
                use_tactical_ai
                or force_ai_turn
                or self.cfg.ai.ai_battle_on_fallback
            )
            # Cost-saving gate: skip VLM on trivial cleanup turns with no skills & no NP to decide (after T1)
            has_decision = (
                use_tactical_ai
                or self.turn_count == 1
                or any(state.skills_ready)
                or any(nv >= 100 for nv in state.np_values)
                or not all(self._master_used[:2])
            )
            if want_ai and has_decision:
                ai_plan = self.ai.decide_battle_turn(
                    cur_screen,
                    state,
                    guide_brief=self.tactical_guide_brief,
                    battle_history=self._battle_history,
                    turn_number=self.turn_count,
                )
                if ai_plan:
                    tag = "AI高难战术" if use_tactical_ai else "AI战局分析"
                    reason = str(ai_plan.get("reason", "") or "").strip()
                    log.info(
                        "🧠 [%s T%d] 目标=%s | 技能=%s | 御主技=%s | 宝具=%s | 色卡=%s%s",
                        tag,
                        self.turn_count,
                        ai_plan.get("target_enemy"),
                        ai_plan.get("skills"),
                        ai_plan.get("master_skills") or [],
                        ai_plan.get("use_np_slots"),
                        ai_plan.get("prefer_color", "AUTO"),
                        f" — {reason}" if reason else "",
                    )
                    self._battle_history.append(
                        f"T{self.turn_count}(波次{state.wave}/{state.total_waves}): "
                        f"技能={ai_plan.get('skills', [])}, 宝具={ai_plan.get('use_np_slots', [])}, 思路={reason[:90]}"
                    )

            # 1. Optional enemy targeting from AI
            if ai_plan and ai_plan.get("target_enemy") in (1, 2, 3):
                e_idx = int(ai_plan["target_enemy"]) - 1
                ex, ey = ENEMY_POS[e_idx]
                log.info("[AI] 切换攻击目标为 %d 号敌方", e_idx + 1)
                self.device.touch(ex, ey, delay=0.25)

            # 2. Cast Skills: AI tactical plan OR local adaptive fallback (only if AI unavailable)
            if ai_plan and isinstance(ai_plan.get("skills"), list):
                for item in ai_plan["skills"]:
                    if isinstance(item, list) and len(item) >= 1:
                        sk = int(item[0])
                        tgt = int(item[1]) if len(item) >= 2 and item[1] in (1, 2, 3) else None
                    elif isinstance(item, int):
                        sk, tgt = item, None
                    else:
                        continue
                    if 1 <= sk <= 9 and state.skills_ready[sk - 1]:
                        self._cast_single_skill(sk, state.alive, state.np_values, explicit_target=tgt)
                        refreshed = self._wait_attack_ready(timeout=4.5)
                        if refreshed is not None:
                            state = self.vision.perceive_battle_main(refreshed)
                # Optional Master Skills commanded by AI (e.g., Evade / Stun / Heal / Burst)
                if isinstance(ai_plan.get("master_skills"), list):
                    for mitem in ai_plan["master_skills"]:
                        if isinstance(mitem, list) and len(mitem) >= 1:
                            ms_idx = int(mitem[0])
                            mtgt = int(mitem[1]) if len(mitem) >= 2 and mitem[1] in (1, 2, 3) else None
                        elif isinstance(mitem, int):
                            ms_idx, mtgt = mitem, None
                        else:
                            continue
                        if 1 <= ms_idx <= 3:
                            self._cast_master_skill_bbc(9 + ms_idx, [mtgt] if mtgt else [], state)
            elif ai_plan is None:
                # Offline / budget-capped fallback: cast DPS slots first, then NPC/support slot (0 Token)
                slot_order: List[int] = []
                for s in self.cfg.gameplay.prefer_dps_slots:
                    if s in (1, 2, 3) and s not in slot_order:
                        slot_order.append(s)
                for s in (1, 2, 3):
                    if s not in slot_order:
                        slot_order.append(s)

                for slot in slot_order:
                    if slot == 3 and not self.cfg.gameplay.cast_npc_skills:
                        continue
                    if not state.alive[slot - 1]:
                        continue
                    for offset in range(3):
                        sk_num = (slot - 1) * 3 + offset + 1
                        if state.skills_ready[sk_num - 1]:
                            self._cast_single_skill(sk_num, state.alive, state.np_values)
                            refreshed = self._wait_attack_ready(timeout=4.5)
                            if refreshed is None:
                                break
                            state = self.vision.perceive_battle_main(refreshed)

                self._cast_master_skills(state)

        # 3. Wait until BATTLE_MAIN is genuinely settled before clicking Attack (prevents skipped Attack / duplicate turns!)
        scr_pre = self._wait_attack_ready(timeout=5.5)
        if scr_pre is None:
            scr_pre = self.device.snapshot()
        scene_pre, _ = self.vision.detect_scene(scr_pre)
        if scene_pre == Scene.BATTLE_MAIN:
            state = self.vision.perceive_battle_main(scr_pre)
            self.device.touch_rect(BTN_ATTACK, delay=0.55)
        elif scene_pre != Scene.BATTLE_CARDS:
            return

        # Wait for card selection screen AND let BOTH command cards and top NP cards finish sliding in!
        # If a single ADB tap on Attack didn't register (still on BATTLE_MAIN), retry tapping Attack once.
        card_screen = None
        attack_retried = False
        for attempt in range(20):
            s = self.device.snapshot()
            sc, _ = self.vision.detect_scene(s)
            if sc == Scene.BATTLE_CARDS:
                time.sleep(0.68)
                card_screen = self.device.snapshot()
                break
            if sc == Scene.BATTLE_MAIN and attempt == 6 and not attack_retried:
                attack_retried = True
                log.info("点击 Attack 后仍在主战斗界面，自动补点一次 Attack 按钮")
                self.device.touch_rect(BTN_ATTACK, delay=0.55)
                continue
            time.sleep(0.12)

        if card_screen is None:
            log.warning("点击 Attack 后未进入选卡界面，跳过本回合选卡")
            return

        self.execute_card_selection(card_screen, state, ai_plan=ai_plan, scripted_nps=scripted_nps)

    def execute_card_selection(
        self,
        card_screen: np.ndarray,
        state: Optional[BattleState] = None,
        ai_plan: Optional[dict] = None,
        scripted_nps: Optional[List[int]] = None,
    ) -> None:
        cards, np_visual_ready = self.vision.perceive_command_cards(card_screen)

        # Determine which NP cards are ready
        def _is_np_ready(s: int, allow_visual_confirm: bool = False) -> bool:
            if state is not None:
                if not state.alive[s - 1]:
                    return False
                if state.np_values[s - 1] >= 100:
                    return True
                # If AI explicitly saw >=100% NP (e.g. glowing 100% digit missed by template match)
                # AND the NP card visibly rendered on the card-select screen, allow it!
                return bool(allow_visual_confirm and np_visual_ready[s - 1])
            return bool(np_visual_ready[s - 1])

        np_slots_to_use: List[int] = []
        if ai_plan and isinstance(ai_plan.get("use_np_slots"), list):
            for s in ai_plan["use_np_slots"]:
                if s in (1, 2, 3) and s not in np_slots_to_use and _is_np_ready(s, allow_visual_confirm=True):
                    np_slots_to_use.append(s)
            # In normal farming/interludes (burst_all_np=True, not holding for enemy Invincible/Evade),
            # never leave a >=100% NP unused if AI omitted it!
            reason_txt = str(ai_plan.get("reason", "") or "")
            holding_for_gimmick = bool(self.tactical_guide_brief) or any(
                k in reason_txt for k in ("无敌", "回避", "留宝具", "保留宝具")
            )
            if not np_slots_to_use and self.cfg.gameplay.burst_all_np and not holding_for_gimmick:
                order = list(self.cfg.gameplay.prefer_dps_slots) + [1, 2, 3]
                for s in order:
                    if s in (1, 2, 3) and s not in np_slots_to_use and _is_np_ready(s):
                        np_slots_to_use.append(s)
        elif scripted_nps is not None:
            for s in scripted_nps:
                if s in (1, 2, 3) and s not in np_slots_to_use and _is_np_ready(s):
                    np_slots_to_use.append(s)
        elif self.cfg.gameplay.burst_all_np:
            # Order NP by prefer_dps_slots first
            order = list(self.cfg.gameplay.prefer_dps_slots) + [1, 2, 3]
            for s in order:
                if s in (1, 2, 3) and s not in np_slots_to_use and _is_np_ready(s):
                    np_slots_to_use.append(s)

        np_slots_to_use = np_slots_to_use[:3]
        prefer_color = str(ai_plan.get("prefer_color", "AUTO")) if ai_plan else "AUTO"
        need_cmd = max(0, 3 - len(np_slots_to_use))
        cmd_indices = pick_best_command_cards(cards, need_cmd, prefer_color=prefer_color)

        log.info(
            "出卡计划: 宝具=%s | 指令卡=%s (手牌: %s)",
            np_slots_to_use,
            [i + 1 for i in cmd_indices],
            [(c.index + 1, c.color, f"adv={c.advantage}", f"star={c.crit_star}", f"grp={c.servant_cluster}") for c in cards],
        )

        # Click NPs first (with slightly longer delay so FGO reliably registers NP card taps), then Command Cards
        for s in np_slots_to_use:
            self.device.touch_rect(NP_CARD_POS[s - 1], delay=0.24)
        for ci in cmd_indices:
            self.device.touch_rect(COMMAND_CARD_POS[ci], delay=0.16)

        # Safety verify: if NP tap was dropped during fly-in, RETRY the NP card(s) FIRST before falling back to normal cards!
        if np_slots_to_use:
            time.sleep(0.45)
            check_scr = self.device.snapshot()
            sc, _ = self.vision.detect_scene(check_scr)
            if sc == Scene.BATTLE_CARDS:
                log.info("仍在选卡界面 -> 先重试点击宝具卡 %s（防止动画滑入期间漏点）", np_slots_to_use)
                for s in np_slots_to_use:
                    self.device.touch_rect(NP_CARD_POS[s - 1], delay=0.25)
                time.sleep(0.42)
                check_scr2 = self.device.snapshot()
                sc2, _ = self.vision.detect_scene(check_scr2)
                if sc2 == Scene.BATTLE_CARDS:
                    log.warning("重试宝具后仍在选卡界面（可能宝具未满或被封印），按 绿->蓝->红 顺序补点剩余普通指令卡")
                    rem_cards = [c for c in cards if c.index not in cmd_indices]
                    rem_indices = pick_best_command_cards(rem_cards, len(rem_cards))
                    for ci in rem_indices[:3]:
                        self.device.touch_rect(COMMAND_CARD_POS[ci], delay=0.16)
                        s2 = self.device.snapshot()
                        if self.vision.detect_scene(s2)[0] != Scene.BATTLE_CARDS:
                            break
        # Brief settle so card-select exit animation completes before the main loop snapshots again
        time.sleep(0.45)


class InterludeRunner:
    """Top-level state machine for automated FGO Interlude farming.

    Supports both standalone continuous farming (`run()`) and single-quest AI handoff
    (`run_single_handoff()`) for BBChannel supervisor integration.
    """

    def __init__(
        self,
        device: BaseDevice,
        vision: VisionEngine,
        ai: FGOAIAgent,
        cfg: AppConfig,
        stop_event: Optional[threading.Event] = None,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.device = device
        self.vision = vision
        self.ai = ai
        self.cfg = cfg
        self.stop_event = stop_event
        self.status_callback = status_callback
        self.battle = AdaptiveBattleEngine(device, vision, ai, cfg)
        self.team_builder = ScratchTeamBuilder(device, vision, cfg)
        self.guide_client = MooncellGuideClient(wiki_api=cfg.gameplay.guide_wiki_url)
        self.completed_quests = 0
        self._unknown_since: Optional[float] = None
        self._static_since: Optional[float] = None
        self._last_unknown_frame: Optional[np.ndarray] = None
        self._loading_since: Optional[float] = None
        self._in_battle = False
        self._saw_story_or_battle = False
        self._formation_steps: List[str] = []
        self._resolving_formation = False
        self._team_confirm_streak = 0
        self._assist_streak = 0
        self._stage_quest_attempts = 0
        self._last_battle_screen: Optional[np.ndarray] = None
        self._current_quest_hint: str = ""
        self._quest_fail_count: int = 0
        self._high_diff_paused: bool = False

    def preload_tactical_guide(self, servant_name: str, quest_title: str = "") -> str:
        """Manually fetch a Mooncell guide and activate Turn-1 Tactical AI for a known high-difficulty quest."""
        wiki_text = self.guide_client.lookup_interlude_guide(servant_name=servant_name, quest_title=quest_title)
        quest_info = {"servant_name": servant_name, "quest_title": quest_title}
        if self.ai.is_ready:
            brief = self.ai.synthesize_tactical_guide(quest_info, wiki_text, battle_screen=None)
        else:
            brief = wiki_text[:800]
        label = quest_title or servant_name or "高难幕间"
        if brief:
            self.battle.activate_tactical_mode(label, brief)
        return brief

    def _on_battle_defeat(self, current_screen: np.ndarray) -> bool:
        """Handle battle wipe/retreat: NEVER spend SQ, look up Mooncell walkthrough, and activate Tactical AI.

        Returns True to continue retrying with Tactical AI, or False if max_fail_retries exceeded.
        """
        self._in_battle = False
        self._quest_fail_count += 1
        max_retries = max(1, int(self.cfg.gameplay.max_fail_retries))
        log.warning("💀 检测到高难幕间战败撤退！（当前关卡第 %d/%d 次失败）", self._quest_fail_count, max_retries)

        if self._quest_fail_count > max_retries:
            self._high_diff_paused = True
            self._emit_status("高难多次失败已暂停(看日志)")
            log.error(
                "⛔ 高难关卡已连续失败 %d 次（达到上限 %d），停止自动重试以免反复翻车！"
                "请查看上方 Mooncell 攻略要点手动微调配队后再继续。",
                self._quest_fail_count,
                max_retries,
            )
            return False

        if not self.cfg.gameplay.high_diff_guide_on_fail or not self.ai.is_ready:
            return True

        self._emit_status("高难翻车 -> 查 Mooncell 攻略中...")
        ref_screen = self._last_battle_screen if self._last_battle_screen is not None else current_screen
        quest_info = self.ai.identify_high_diff_context(ref_screen, recent_quest_hint=self._current_quest_hint)
        servant_name = quest_info.get("servant_name", "")
        quest_title = quest_info.get("quest_title", "")
        log.info("🔍 识别高难关卡信息: %s", quest_info)

        wiki_text = self.guide_client.lookup_interlude_guide(servant_name=servant_name, quest_title=quest_title)
        tactical_brief = self.ai.synthesize_tactical_guide(quest_info, wiki_text, battle_screen=ref_screen)
        if not tactical_brief:
            tactical_brief = (
                f"本关此前常规机刷失败一次（{quest_info.get('observed_gimmicks', '存在高难机制')}）。"
                "请逐回合观察敌方气槽和头上回避/无敌图标，留好回避/无敌/御主技能应对敌方宝具，避免盲交技能。"
            )
        label = quest_title or servant_name or "高难幕间"
        self.battle.activate_tactical_mode(label, tactical_brief)
        self._emit_status(f"已查攻略: {label[:8]} 重打中")
        return True

    def _emit_status(self, text: str) -> None:
        if self.status_callback:
            try:
                self.status_callback(text)
            except Exception:
                pass

    def _should_stop(self) -> bool:
        return bool(self.stop_event and self.stop_event.is_set())

    def run_single_handoff(
        self,
        max_minutes: float = 20.0,
        handback_on_next_assist: bool = False,
        interlude_guard: Optional[bool] = None,
    ) -> str:
        """Take over ONE unsupported battle/story chain (or Interlude navigation) from BBChannel,
        then return cleanly once FGO reaches a BBC-resumable screen.

        - When `handback_on_next_assist=True` (used by Interlude Free-Quest guard), returns to
          BBChannel as soon as navigation lands cleanly on the next real Interlude's `ASSIST_SELECT`
          (without fighting a normal battle that BBChannel can handle natively).
        - `max_minutes` acts as a per-quest inactivity deadline (resets every time a battle completes),
          so multi-arrow locked-formation Interludes with no ASSIST_SELECT screen in between never abort mid-run.

        Returns a short outcome string: 'handed_back', 'stopped', 'timeout', or 'failed'.
        """
        log.info("⚡ [AI接管] 开始接管当前异常/导航环节，就位后将自动交还 BBChannel 机刷！")
        self._emit_status("AI接管中: 导航/处理关卡")
        self.completed_quests = 0
        self._in_battle = False
        self._saw_story_or_battle = False
        self._resolving_formation = False
        self._formation_steps.clear()
        self.team_builder.reset()
        self._team_confirm_streak = 0
        self._assist_streak = 0
        guard = self.cfg.gameplay.interlude_guard if interlude_guard is None else bool(interlude_guard)
        return self._run_loop(
            handoff_single=True,
            per_quest_timeout_s=max_minutes * 60.0,
            handback_on_next_assist=handback_on_next_assist,
            interlude_guard=guard,
        )

    def _eat_apple(self, screen: np.ndarray) -> bool:
        if not self.cfg.gameplay.eat_apple:
            log.info("AP 不足且未开启自动吃苹果，停止刷本。")
            return False

        # If decide button is already visible, click confirm directly
        if self.vision.match(screen, self.vision.bpath("apple_decide.png"), roi=(1100, 760, 1450, 930), threshold=0.75).found:
            log.info("确认吃苹果补充 AP")
            self.device.touch_rect(BTN_APPLE_DECIDE, delay=0.8)
            return True

        for apple in self.cfg.gameplay.apple_priority:
            m = self.vision.find_apple(screen, apple)
            if m.found:
                log.info("选择吃 [%s] 苹果补充 AP", apple)
                self.device.touch(m.center[0], m.center[1], delay=0.6)
                scr2 = self.device.snapshot()
                if self.vision.match(scr2, self.vision.bpath("apple_decide.png"), roi=(1100, 760, 1450, 930), threshold=0.72).found:
                    self.device.touch_rect(BTN_APPLE_DECIDE, delay=1.0)
                return True

        # Scroll down inside apple list once to check bronze/blue apples
        log.info("当前视图未找到设定苹果，尝试下拉苹果列表")
        self.device.swipe(960, 720, 960, 350, duration_ms=400, delay=0.6)
        scr_after = self.device.snapshot()
        for apple in self.cfg.gameplay.apple_priority:
            m = self.vision.find_apple(scr_after, apple)
            if m.found:
                log.info("下拉后选择吃 [%s] 苹果补充 AP", apple)
                self.device.touch(m.center[0], m.center[1], delay=0.6)
                self.device.touch_rect(BTN_APPLE_DECIDE, delay=1.0)
                return True

        log.warning("所有配置种类的苹果均已用完，停止刷本。")
        self.device.touch_rect(BTN_APPLE_CLOSE, delay=0.4)
        return False

    def _handle_ai_action(self, action_obj: Optional[Dict], current_screen: Optional[np.ndarray] = None) -> bool:
        """Execute a structured action returned by VLM (supports discrete formation actions + retreat + 1080p clicks).
        Returns False if runner should stop ('done', 'give_up', or 'high_diff_paused').
        """
        if not action_obj:
            return True
        act = str(action_obj.get("action", "wait")).lower().strip()
        reason = str(action_obj.get("reason", "") or "")
        if any(k in reason for k in ("幕间", "关卡", "Interlude", "强化")):
            self._current_quest_hint = reason

        if act in ("done", "give_up"):
            log.info("[AI] 结束信号 (%s): %s", act, reason)
            return False

        # Battle defeat / retreat handling (NEVER spend Saint Quartz!)
        is_retreat = (act == "retreat") or (
            self._in_battle and act == "click" and any(k in reason for k in ("撤退", "败北", "全员退场", "不复活"))
        )
        if is_retreat:
            x = int(action_obj.get("x", 560) or 560)
            y = int(action_obj.get("y", 860) or 860)
            log.warning("[AI] 战斗败北 -> 点击『撤退』(%d, %d)（绝不消耗圣晶石复活）— %s", x, y, reason)
            self.device.touch(x, y, delay=1.2)
            scr_for_guide = current_screen if current_screen is not None else self.device.snapshot()
            return self._on_battle_defeat(scr_for_guide)

        if act == "start":
            log.info("[AI] 编制限制已满足，点击『开始任务』: %s", reason)
            self._resolving_formation = False
            self._team_confirm_streak = 0
            self.device.touch_rect(BTN_START_BATTLE, delay=1.2)
            return True

        # Exact calibrated 1920x1080 discrete FGO formation buttons (zero misclicks!)
        discrete_map: Dict[str, Tuple[int, int]] = {
            "close_popup": (960, 905),
            "confirm_popup": (1250, 905),
            "cancel_popup": (670, 905),
            "choose_support_source": (1240, 720),
            "choose_own_source": (685, 720),
            "auto_form": (450, 955),
            "decide": (1760, 995),
            "click_slot_1": (195, 520),
            "click_slot_2": (500, 520),
            "click_slot_3": (805, 520),
            "click_slot_4": (1125, 520),
            "click_slot_5": (1430, 520),
            "click_slot_6": (1735, 520),
        }
        if act in discrete_map:
            px, py = discrete_map[act]
            log.info("[AI] 精确动作 %s -> (%d, %d) — %s", act, px, py, reason)
            self.device.touch(px, py, delay=0.9)
            return True

        if act == "click":
            x = int(action_obj.get("x", 960))
            y = int(action_obj.get("y", 540))
            log.info("[AI] 点击 (%d, %d) — %s", x, y, reason)
            self.device.touch(x, y, delay=0.8)
            return True
        if act == "swipe":
            x1 = int(action_obj.get("x", 960))
            y1 = int(action_obj.get("y", 720))
            x2 = int(action_obj.get("x2", 960))
            y2 = int(action_obj.get("y2", 320))
            log.info("[AI] 滑动 (%d,%d)->(%d,%d) — %s", x1, y1, x2, y2, reason)
            self.device.swipe(x1, y1, x2, y2, duration_ms=450, delay=0.8)
            return True
        log.info("[AI] 等待 — %s", reason)
        time.sleep(1.5)
        return True

    def run(self) -> None:
        log.info("🚀 启动 AI 幕间物语自动连刷 (server=%s, max_quests=%s, ai=%s)",
                 self.cfg.gameplay.server,
                 self.cfg.gameplay.max_quests or "无限",
                 "启用" if self.ai.is_ready else "纯规则模式")
        log.info("按 Ctrl+C 可随时安全停止。")
        self._run_loop(
            handoff_single=False,
            per_quest_timeout_s=None,
            handback_on_next_assist=False,
            interlude_guard=self.cfg.gameplay.interlude_guard,
        )

    def _run_loop(
        self,
        handoff_single: bool,
        per_quest_timeout_s: Optional[float],
        handback_on_next_assist: bool = False,
        interlude_guard: bool = True,
    ) -> str:
        deadline = (time.time() + per_quest_timeout_s) if per_quest_timeout_s is not None else None
        nav_acted = False
        snap_err_streak = 0
        while True:
            if self._should_stop():
                log.info("收到停止信号，退出循环。")
                return "stopped"
            if getattr(self.ai, "tracker", None) is not None and self.ai.tracker.budget_exceeded():
                log.error("⛔ 已达 AI 预算上限，停止当前接管并暂停。")
                return "budget_exceeded"
            if deadline is not None and time.time() > deadline:
                log.warning("单场 AI 接管超时，退出接管。")
                return "timeout"
            if not handoff_single and self.cfg.gameplay.max_quests > 0 and self.completed_quests >= self.cfg.gameplay.max_quests:
                log.info("✅ 已完成设定的 %d 次幕间/战斗任务，任务结束。", self.completed_quests)
                return "done"

            try:
                screen = self.device.snapshot()
                snap_err_streak = 0
            except Exception as e:
                snap_err_streak += 1
                log.warning("⚠️ 截屏偶发失败 (%d/5): %s", snap_err_streak, e)
                if snap_err_streak >= 5:
                    raise
                time.sleep(1.0)
                continue
            scene, match = self.vision.detect_scene(screen)

            # In single-quest BBC handoff mode: BBChannel's Start button ONLY accepts
            # Assist Select / Team Confirm / Loading / Battle (NOT Interlude Menu or gotoStage!).
            # When interlude_guard=True, NEVER hand back on RUN_AGAIN (that means a Free Quest!);
            # close RUN_AGAIN first, navigate to the next real Interlude, and hand back at ASSIST_SELECT!
            # Do NOT hand back while tactical_guide_brief is active (retrying a failed high-difficulty boss!)
            if handoff_single and not self._in_battle and not self._resolving_formation and not self.battle.tactical_guide_brief:
                finished_one = (self.completed_quests >= 1) or self._saw_story_or_battle
                ready_for_handback = finished_one or (handback_on_next_assist and nav_acted)
                handback_scenes = (Scene.ASSIST_SELECT,) if interlude_guard else (Scene.ASSIST_SELECT, Scene.RUN_AGAIN)
                if ready_for_handback and scene in handback_scenes:
                    log.info("✅ [AI接管] 已就位下一关 %s（BBC 可直接接管阶段），交还给 BBChannel 继续机刷！", scene.value)
                    self._emit_status("已就位助战页，交还BBC")
                    return "handed_back"

            if scene != Scene.ASSIST_SELECT:
                nav_acted = True

            if scene != Scene.UNKNOWN:
                self._unknown_since = None
                self._static_since = None
                self._last_unknown_frame = None
            if scene != Scene.LOADING:
                self._loading_since = None
            if scene != Scene.TEAM_CONFIRM:
                self._team_confirm_streak = 0
            if scene != Scene.ASSIST_SELECT:
                self._assist_streak = 0
            if scene in (Scene.BATTLE_MAIN, Scene.STORY_SKIP, Scene.ASSIST_SELECT, Scene.TEAM_CONFIRM):
                self._stage_quest_attempts = 0

            # If we left team/formation screens completely into battle/story/result/support-missing, exit formation-resolve mode.
            # Also exit immediately upon Scene.LOADING after clicking '开始任务' (battle is loading!).
            # NOTE: Keep formation mode active on Scene.ASSIST_SELECT while ScratchTeamBuilder is picking the
            # restricted guest support servant via '从助战中编队'!
            exit_formation_scenes = (
                Scene.BATTLE_MAIN, Scene.BATTLE_CARDS, Scene.STORY_SKIP, Scene.BATTLE_RESULT, Scene.SUPPORT_MISSING
            )
            if not self.team_builder.active:
                exit_formation_scenes = exit_formation_scenes + (Scene.ASSIST_SELECT,)
            elif self.team_builder.start_attempts > 0:
                exit_formation_scenes = exit_formation_scenes + (Scene.LOADING,)
            if self._resolving_formation and scene in exit_formation_scenes:
                self._resolving_formation = False
                self._formation_steps.clear()
                self.team_builder.reset()

            # While actively building a scratch team at 0 Token, let ScratchTeamBuilder drive all formation screens
            if self.team_builder.active and scene in (
                Scene.FORMATION_RESTRICTED, Scene.TEAM_CONFIRM, Scene.ASSIST_SELECT, Scene.UNKNOWN
            ):
                self._emit_status("AI接管中: 肖像自动组队")
                tb_res = self.team_builder.step(screen, scene)
                if tb_res == "continue":
                    continue
                # Fallback to VLM formation resolver if ScratchTeamBuilder hits an unusual edge case
                self.team_builder.reset()
                if not self.ai.is_ready:
                    log.error("自动组队遇到特殊限制且未配置 AI API Key，暂停等待人工处理。")
                    break

            # While actively resolving a formation restriction with AI, keep letting AI drive team-editing screens
            if self._resolving_formation and not self.team_builder.active and scene in (
                Scene.FORMATION_RESTRICTED, Scene.TEAM_CONFIRM, Scene.UNKNOWN
            ):
                if len(self._formation_steps) >= 15:
                    log.error("自动调整编制限制已尝试 15 步仍未完成，暂停等待人工处理。")
                    break
                act = self.ai.resolve_formation_restriction(screen, self._formation_steps)
                if act:
                    self._formation_steps.append(f"{act.get('action')}: {act.get('reason', '')}")
                if not self._handle_ai_action(act):
                    break
                continue

            if scene == Scene.RECONNECT:
                log.warning("检测到断线重连提示，点击重试")
                self.device.touch_rect(BTN_RECONNECT, delay=1.5)

            elif scene == Scene.SUPPORT_MISSING:
                log.warning("⚠️ 检测到『该支援角色不存在』加载弹窗（0 Token 本地识别）-> 点击『退出』返回重选助战！")
                self.device.touch_rect(BTN_MODAL_EXIT, delay=1.5)

            elif scene == Scene.STORY_SKIP:
                self._saw_story_or_battle = True
                self._stage_quest_attempts = 0
                self._emit_status("AI接管中: 跳过剧情")
                log.info("检测到剧情跳过按钮 -> 跳过剧情")
                self.device.touch(match.center[0], match.center[1], delay=0.5)
                # Confirm skip popup
                self.device.touch_rect(BTN_SKIP_YES, delay=0.8)

            elif scene == Scene.ASSIST_SELECT:
                self._formation_steps.clear()
                self._stage_quest_attempts = 0
                self._assist_streak += 1
                if self._assist_streak >= 4 and self.ai.is_ready:
                    log.warning("助战界面连续点击 %d 次未离开，交由 AI 识别助战/弹窗", self._assist_streak)
                    act = self.ai.resolve_unknown_or_menu(screen, "当前在助战选择界面多次点击首位未进入编队，请检查是否有弹窗或选择可用助战")
                    self._assist_streak = 0
                    if not self._handle_ai_action(act):
                        break
                else:
                    log.info("助战选择界面（免校验，兼容锁 NPC 助战）-> 直接选第 1 个助战")
                    self.device.touch_rect(BTN_ASSIST_FIRST, delay=0.8)

            elif scene == Scene.FORMATION_RESTRICTED:
                log.warning("⚠️ 检测到『编制限制 / 编成条件』！")
                if self.cfg.gameplay.auto_build_restricted_team:
                    self._resolving_formation = True
                    self._formation_steps.clear()
                    self.team_builder.start()
                    self._emit_status("AI接管中: 肖像自动组队")
                    tb_res = self.team_builder.step(screen, scene)
                    if tb_res == "continue":
                        continue
                    self.team_builder.reset()
                if not self.ai.is_ready:
                    log.error("当前未配置 AI API Key，无法自动解析编制限制。请手动调整编队或配置 AI 后重试。")
                    time.sleep(3.0)
                    continue
                self._resolving_formation = True
                act = self.ai.resolve_formation_restriction(screen, self._formation_steps)
                if act:
                    self._formation_steps.append(f"{act.get('action')}: {act.get('reason', '')}")
                if not self._handle_ai_action(act):
                    break

            elif scene == Scene.TEAM_CONFIRM:
                # Proactively detect restricted/empty frontline slots on TEAM_CONFIRM even if popup was already closed
                if self.cfg.gameplay.auto_build_restricted_team and self._team_confirm_streak == 0:
                    slots = analyze_team_slots(screen)
                    if any(s == "restricted_empty" for s in slots) or any(s == "empty" for s in slots[:3]):
                        log.warning("⚠️ 编队确认界面检测到限制/前排空位 (%s) -> 启动 0-Token 肖像自动组队！", slots)
                        self._resolving_formation = True
                        self._formation_steps.clear()
                        self.team_builder.start()
                        self._emit_status("AI接管中: 肖像自动组队")
                        if self.team_builder.step(screen, scene) == "continue":
                            continue
                        self.team_builder.reset()

                self._team_confirm_streak += 1
                if self._team_confirm_streak >= 2:
                    log.warning("⚠️ 连续点击『开始任务』%d 次均未出击（疑似被『编制限制 / 先发成员不足』弹窗拦截）！", self._team_confirm_streak)
                    if self.cfg.gameplay.auto_build_restricted_team:
                        self._resolving_formation = True
                        self._formation_steps.clear()
                        self.team_builder.start()
                        if self.team_builder.step(screen, scene) == "continue":
                            continue
                        self.team_builder.reset()
                    if not self.ai.is_ready:
                        log.error("未配置 AI，请手动关闭编制限制并调整队伍后继续。")
                        time.sleep(3.0)
                        continue
                    self._resolving_formation = True
                    self._formation_steps.clear()
                    act = self.ai.resolve_formation_restriction(screen, self._formation_steps)
                    if act:
                        self._formation_steps.append(f"{act.get('action')}: {act.get('reason', '')}")
                    if not self._handle_ai_action(act):
                        break
                    continue

                self._formation_steps.clear()
                self.battle.reset_battle()
                log.info("编队确认界面（已跳过从者一致校验）-> 直接出击！")
                self.device.touch(match.center[0], match.center[1], delay=1.2)

            elif scene == Scene.BATTLE_MAIN:
                self._in_battle = True
                self._saw_story_or_battle = True
                self._last_battle_screen = screen
                mode_tag = "高难AI战术" if self.battle.tactical_guide_brief else "AI接管中"
                self._emit_status(f"{mode_tag}: 战斗T{self.battle.turn_count + 1}")
                self.battle.execute_battle_turn(screen)

            elif scene == Scene.BATTLE_CARDS:
                self._in_battle = True
                self._saw_story_or_battle = True
                self.battle.execute_card_selection(screen)

            elif scene == Scene.BATTLE_RESULT:
                if self._in_battle:
                    self._in_battle = False
                    self.completed_quests += 1
                    self._quest_fail_count = 0
                    if self.battle.tactical_guide_brief:
                        self.battle.clear_tactical_mode()
                    if per_quest_timeout_s is not None:
                        deadline = time.time() + per_quest_timeout_s
                    log.info("🎉 战斗结束！累计完成：%d 场", self.completed_quests)
                # Click matched next button or safe skip area
                if self.vision.match(screen, self.vision.bpath("next.png"), roi=(1460, 870, 1900, 1060), threshold=0.72).found:
                    self.device.touch_rect(BTN_NEXT, delay=0.6)
                else:
                    self.device.touch(BTN_SKIP_ANIM[0], BTN_SKIP_ANIM[1], delay=0.5)

            elif scene == Scene.FRIEND_APPLY:
                if self.cfg.gameplay.decline_friend_request:
                    log.info("好友申请弹窗 -> 拒绝")
                    self.device.touch_rect(BTN_DECLINE_FRIEND, delay=0.6)
                else:
                    self.device.touch_rect((1200, 880, 1500, 970), delay=0.6)

            elif scene == Scene.RUN_AGAIN:
                log.warning("⚠️ 检测到『连续出击』弹窗（幕间物语不会出现此弹窗，说明误入自由关卡）-> 点击『关闭』退出自由关卡！")
                self.device.touch_rect(BTN_RUN_AGAIN_CLOSE, delay=1.0)

            elif scene == Scene.APPLE_DIALOG:
                if not self._eat_apple(screen):
                    break

            elif scene == Scene.INTERLUDE_GOTO_STAGE:
                # Strictly prioritize the topmost playable Interlude card (Slot 0) even if Slot 1/2 has '前往故事的舞台'!
                top_entry = self.vision.find_topmost_interlude_entry(screen)
                if top_entry is not None and top_entry[0] == "direct":
                    self._stage_quest_attempts = 0
                    log.info("🎯 [幕间总列表] 最上方第 1 个为直接进入幕间（优先于下方『前往故事的舞台』）-> 0 Token 点击 %s", top_entry[1])
                    self.device.touch(top_entry[1][0], top_entry[1][1], delay=1.6)
                else:
                    m_top = self.vision.match(screen, self.vision.ipath("gotoStage.png"), roi=(1020, 130, 1750, 540), threshold=0.75)
                    target_pt = top_entry[1] if top_entry is not None else (m_top.center if m_top.found else match.center)
                    self._stage_quest_attempts = 0
                    log.info("幕间列表 -> 点击最上方『前往故事的舞台』 %s", target_pt)
                    self.device.touch(target_pt[0], target_pt[1], delay=1.8)

            elif scene == Scene.INTERLUDE_MENU:
                m_inter = self.vision.match(screen, self.vision.ipath("gotoInterlude.png"), roi=(0, 80, 360, 320), threshold=0.75)
                if m_inter.found:
                    # We are INSIDE a chapter stage (which can contain brown Interludes, green Free Quests, or red Rank Up quests!).
                    # First use 0-Token color classification on slot 0 (Interlude=brown, Free Quest=green, Rank Up=red):
                    top_kind = classify_stage_top_quest(screen)
                    if top_kind in ("free_quest", "rankup"):
                        kind_lbl = "绿色『自由关卡』" if top_kind == "free_quest" else "红色『强化任务/非幕间』"
                        log.info("🛡️ [颜色识别] 章节舞台最上方是%s（本舞台幕间已清空）-> 0 Token 点击左上角『前往幕间物语』返回总列表！", kind_lbl)
                        self._stage_quest_attempts = 0
                        self.device.touch(m_inter.center[0], m_inter.center[1], delay=1.5)
                    elif top_kind == "interlude" and self._stage_quest_attempts < 2:
                        self._stage_quest_attempts += 1
                        log.info("🎯 [颜色识别] 章节舞台最上方是棕色『幕间物语』-> 0 Token 直接点击进入 (第 %d 次)！", self._stage_quest_attempts)
                        self.device.touch(1400, 270, delay=1.6)
                    elif self._stage_quest_attempts < 2 and self.ai.is_ready:
                        self._stage_quest_attempts += 1
                        log.info("已在幕间舞台（颜色未命中常规棕/绿/红）-> 交由 AI 严格区分『幕间物语』与『自由关卡/强化任务』(第 %d 次)", self._stage_quest_attempts)
                        act = self.ai.resolve_unknown_or_menu(
                            screen,
                            "当前处于某章节的舞台关卡列表界面（左上角有『前往幕间物语』返回按钮）。"
                            "请注意严格区分『幕间物语』(棕色横幅) 与『自由关卡』(绿色横幅)、『强化任务』(红色横幅)："
                            "1. 只有当右侧列表中明确存在未通关的棕色『幕间物语』关卡时，才点击最顶部第 1 个未通关棕色幕间物语条目进入！"
                            "2. 严禁点击绿色普通『自由关卡』、红色『强化任务』(Rank Up Quest) 或已标注 CLEAR 的关卡！"
                            "3. 如果右侧已经没有任何未通关的『幕间物语』关卡，请直接点击左上角『前往幕间物语』按钮返回幕间总列表！",
                        )
                        if not self._handle_ai_action(act):
                            return "done"
                    else:
                        log.info("当前幕间舞台已无未通关幕间关卡（尝试=%d）-> 点击左上角『前往幕间物语』返回总列表", self._stage_quest_attempts)
                        self._stage_quest_attempts = 0
                        self.device.touch(m_inter.center[0], m_inter.center[1], delay=1.5)
                else:
                    # 1) Chaldea Gate hub ('迦勒底之门'): go straight to the brown '幕间物语' banner (NEVER '强化任务' or '每日任务'!)
                    chaldea_btn = self.vision.find_chaldea_gate_interlude_button(screen)
                    if chaldea_btn is not None:
                        self._stage_quest_attempts = 0
                        log.info("🛡️ [迦勒底之门] 0-Token 精准点击中间棕色『幕间物语』入口 %s（跳过每日任务与强化任务）", chaldea_btn)
                        self.device.touch(chaldea_btn[0], chaldea_btn[1], delay=1.6)
                        continue
                    # 2) Accidentally entered '强化任务' / '每日任务' red quest list -> exit immediately via top-left '关闭'!
                    non_inter = self.vision.detect_non_interlude_quest_list(screen)
                    if non_inter is not None:
                        self._stage_quest_attempts = 0
                        log.warning("🛡️ [防误刷强化/日常] 检测到误入非幕间列表 (%s) -> 0-Token 点击左上角『关闭』退回迦勒底之门！", non_inter)
                        self.device.touch_rect(BTN_SERVANT_SELECT_CLOSE, delay=1.5)
                        continue
                    # 3) Genuine '幕间物语' master list
                    top_entry = self.vision.find_topmost_interlude_entry(screen)
                    if top_entry is not None and self._stage_quest_attempts < 2:
                        self._stage_quest_attempts += 1
                        log.info(
                            "🎯 [幕间总列表] 0-Token 严格按从上到下优先点击第 1 个幕间关卡 (%s, 第 %d 次) -> %s",
                            top_entry[0],
                            self._stage_quest_attempts,
                            top_entry[1],
                        )
                        self.device.touch(top_entry[1][0], top_entry[1][1], delay=1.6)
                    elif self.ai.is_ready:
                        act = self.ai.resolve_unknown_or_menu(
                            screen,
                            "当前处于菜单/终端/地图/关卡列表界面。目标只刷『幕间物语』，严禁刷普通自由关卡、每日任务或红色『强化任务』(Rank Up Quest)："
                            "1. 如果画面是『强化任务』或『每日任务』列表（右上角写着『强化任务』/『每日任务』、右侧为红色关卡卡片），严禁点击任何关卡！必须立刻点击左上角『关闭』退出！"
                            "2. 如果画面是『幕间物语』列表，必须严格按从上到下顺序优先点击最顶部第 1 个未通关的棕色幕间关卡"
                            "（严禁跳过第 1 个去点第 2 个）；只有最顶部第 1 个明确标注『前往故事的舞台』时才点『前往故事的舞台』。"
                            "3. 如果画面是『迦勒底之门』界面，必须点击中间棕色的『幕间物语』入口，严禁点绿色的『每日任务』或红色的『强化任务』！"
                            "4. 如果画面是主界面『终端』(左上角有『通知』、右上角有『交换道具』、右侧是各章节横幅)："
                            "   若底部菜单展开着先点右下『关闭』，然后在右侧横幅区域滑动找到『迦勒底之门』并点击进入！严禁再点右下角『菜单』！"
                            "5. 如果画面在某具体章节地图内（左上角有『管理室』），点击左上角『管理室』返回终端。",
                        )
                        if not self._handle_ai_action(act):
                            return "done"
                    else:
                        # Non-AI fallback: click first quest banner on the right list (standard FGO quest list)
                        log.info("菜单/列表界面（无 AI 模式）-> 尝试点击右侧首个关卡条目")
                        self.device.touch(1400, 275, delay=1.0)

            elif scene == Scene.LOADING:
                now = time.time()
                if self._loading_since is None:
                    self._loading_since = now
                loading_elapsed = now - self._loading_since
                if loading_elapsed >= 90.0 and self.ai.is_ready:
                    log.warning("LOADING 界面持续 %.1fs（疑似被未知半透明弹窗遮挡）-> 唤醒 AI 处理", loading_elapsed)
                    act = self.ai.resolve_unknown_or_menu(
                        screen,
                        "加载界面长时间未完成，可能弹出了半透明错误提示框（如『该支援角色不存在』『退出』『重试』），若有弹窗请点击退出/确定按钮，若纯加载中返回 wait",
                    )
                    self._loading_since = time.time()
                    if not self._handle_ai_action(act):
                        return "done"
                else:
                    time.sleep(0.8)

            else:  # Scene.UNKNOWN
                now = time.time()
                if self._unknown_since is None:
                    self._unknown_since = now
                    self._static_since = now
                    self._last_unknown_frame = screen
                    time.sleep(self.cfg.gameplay.loop_interval)
                    continue

                # Motion gate: if pixels are actively changing (NP/attack animation, enemy turn, fade),
                # it is NOT stuck — reset static timer and NEVER waste AI tokens!
                diff = frame_diff_score(self._last_unknown_frame, screen) if self._last_unknown_frame is not None else 99.0
                self._last_unknown_frame = screen
                if diff >= self.cfg.ai.static_diff_threshold:
                    self._static_since = now
                    log.debug("画面动画播放中 (diff=%.2f)，等待不调用 AI", diff)
                    time.sleep(self.cfg.gameplay.loop_interval)
                    continue

                static_elapsed = now - (self._static_since or now)
                if self.ai.is_ready and static_elapsed >= self.cfg.ai.stuck_seconds_for_ai:
                    log.info("画面真正静止未知已持续 %.1fs (diff=%.2f) -> 唤醒 VLM 视觉脱困", static_elapsed, diff)
                    hint = (
                        "画面已静止不动数秒且未命中常规模板，可能遇到全员退场/撤退续关弹窗（严禁点圣晶石，返回retreat点撤退）、"
                        "强化解锁弹窗、奖励弹窗、纯剧情对话或幕间列表"
                    )
                    act = self.ai.resolve_unknown_or_menu(screen, hint)
                    self._static_since = time.time()
                    if not self._handle_ai_action(act, current_screen=screen):
                        if self._high_diff_paused:
                            return "high_diff_paused"
                        break
                else:
                    # Only lightly tap to advance post-battle/dialog animations when NOT mid-battle-animation
                    if not self._in_battle and static_elapsed >= 2.5:
                        self.device.touch(BTN_SKIP_ANIM[0], BTN_SKIP_ANIM[1], delay=0.4)
                    else:
                        time.sleep(self.cfg.gameplay.loop_interval)

        return "failed"
