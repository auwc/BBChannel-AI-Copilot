"""Automated verification suite for ai_interlude modules using real BBChannel assets."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai_agent import draw_coordinate_grid, encode_image_b64, extract_json
from battle_engine import AdaptiveBattleEngine, InterludeRunner, pick_best_command_cards
from config import APP_DIR, BBC_ROOT, load_config
from device import BaseDevice, CoordMapper
from vision import CardInfo, Scene, VisionEngine, imread_unicode


class MockDevice(BaseDevice):
    """In-memory mock device that replays screenshots and records actions."""

    def __init__(self, screens: List[np.ndarray]) -> None:
        super().__init__(jitter_px=0, action_delay=0.0, dry_run=False)
        self.screens = screens
        self.idx = 0
        self.actions: List[Tuple[str, tuple]] = []

    def connect(self) -> None:
        pass

    def raw_snapshot(self) -> np.ndarray:
        img = self.screens[min(self.idx, len(self.screens) - 1)]
        if self.idx < len(self.screens) - 1:
            self.idx += 1
        return img

    def raw_touch(self, x: int, y: int) -> None:
        self.actions.append(("touch", (x, y)))

    def raw_swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None:
        self.actions.append(("swipe", (x1, y1, x2, y2, duration_ms)))


class TestAIInterlude(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(APP_DIR / "config.json")
        self.vision = VisionEngine(self.cfg.assets_dir(), server="CH")

    def test_config_and_adb_resolution(self) -> None:
        self.assertEqual(self.cfg.gameplay.server, "CH")
        self.assertEqual(self.cfg.device.adb_serial, "127.0.0.1:7555")
        adb_path = self.cfg.resolve_adb_path()
        self.assertTrue(Path(adb_path).is_file(), f"Bundled adb not found: {adb_path}")

    def test_coord_mapper_aspect_ratios(self) -> None:
        # Exact 16:9
        m1 = CoordMapper(1920, 1080)
        self.assertEqual(m1.pt_to_device(960, 540), (960, 540))

        # Ultrawide 2400x1080 (dx = 240)
        m2 = CoordMapper(2400, 1080)
        self.assertEqual(m2.pt_to_device(0, 0), (240, 0))
        self.assertEqual(m2.pt_to_device(960, 540), (1200, 540))

        # Normalize ultrawide canvas -> 1920x1080
        canvas = np.zeros((1080, 2400, 3), dtype=np.uint8)
        norm = m2.normalize_screen(canvas)
        self.assertEqual(norm.shape, (1080, 1920, 3))

    def test_vision_on_real_workspace_screenshots(self) -> None:
        # Verify real error/game images in workspace load and classify accurately
        expected_map = {
            "checkNpErrorImage.png": Scene.BATTLE_MAIN,
            "checkAliveErrorImage.png": Scene.BATTLE_MAIN,
            "checkTeamErrorImage.png": Scene.TEAM_CONFIRM,
        }
        for fname in ("gamewnd.png", "checkNpErrorImage.png", "checkAliveErrorImage.png", "checkTeamErrorImage.png"):
            p = BBC_ROOT / fname
            if p.is_file():
                img = imread_unicode(p)
                self.assertIsNotNone(img)
                norm = CoordMapper(img.shape[1], img.shape[0]).normalize_screen(img)
                scene, match = self.vision.detect_scene(norm)
                print(f"  [real img] {fname} ({img.shape[1]}x{img.shape[0]}) -> {scene.value} (score={match.score:.3f})")
                if fname in expected_map:
                    self.assertEqual(scene, expected_map[fname])

    def test_synthetic_scene_detection(self) -> None:
        # Place real templates onto a 1920x1080 canvas and verify exact detection
        cases = [
            (self.vision.bpath("attack.png"), (1700, 960), Scene.BATTLE_MAIN),
            (self.vision.bpath("back.png"), (1720, 990), Scene.BATTLE_CARDS),
            (self.vision.bpath("bzxz.png"), (800, 400), Scene.FORMATION_RESTRICTED),
            (self.vision.bpath("start_battle.png"), (1660, 960), Scene.TEAM_CONFIRM),
            (self.vision.bpath("listupdatebtn.png"), (1350, 165), Scene.ASSIST_SELECT),
            (self.vision.bpath("needSkip1.png"), (1720, 40), Scene.STORY_SKIP),
            (self.vision.ipath("gotoStage.png"), (1150, 200), Scene.INTERLUDE_GOTO_STAGE),
            (self.vision.ipath("gotoInterlude.png"), (40, 150), Scene.INTERLUDE_MENU),
        ]
        for tmpl_path, (x, y), expected in cases:
            tmpl = imread_unicode(tmpl_path)
            self.assertIsNotNone(tmpl, f"Missing template {tmpl_path}")
            canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
            th, tw = tmpl.shape[:2]
            canvas[y:y + th, x:x + tw] = tmpl
            scene, m = self.vision.detect_scene(canvas)
            self.assertEqual(scene, expected, f"Failed on {tmpl_path.name}: got {scene}")
            self.assertGreater(m.score, 0.95)

    def test_card_picker_brave_chain_and_weak(self) -> None:
        cards = [
            CardInfo(0, "Q", advantage=0, crit_star=10, sealed=False, servant_cluster=1),
            CardInfo(1, "B", advantage=1, crit_star=30, sealed=False, servant_cluster=0),
            CardInfo(2, "B", advantage=1, crit_star=20, sealed=False, servant_cluster=0),
            CardInfo(3, "A", advantage=1, crit_star=10, sealed=False, servant_cluster=0),
            CardInfo(4, "B", advantage=-1, crit_star=0, sealed=True, servant_cluster=2),
        ]
        picked = pick_best_command_cards(cards, 3)
        # Should pick the 3 weak cards from servant_cluster=0 (Brave Chain), Buster first!
        self.assertEqual(set(picked), {1, 2, 3})
        self.assertIn(picked[0], (1, 2))

    def test_ai_helpers(self) -> None:
        raw = '```json\n{"action": "click", "x": 1400, "y": 320, "reason": "进入幕间"}\n```'
        parsed = extract_json(raw)
        self.assertEqual(parsed["action"], "click")
        self.assertEqual(parsed["x"], 1400)

        canvas = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        grid = draw_coordinate_grid(canvas)
        self.assertEqual(grid.shape, (1080, 1920, 3))
        b64 = encode_image_b64(canvas, add_grid=True)
        self.assertGreater(len(b64), 1000)

        # Verify UsageTracker calculation with cache hits
        import tempfile
        from types import SimpleNamespace
        from ai_agent import UsageTracker
        from config import AIConfig

        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "usage.jsonl"
            tr = UsageTracker(AIConfig(model="deepseek-flash"), log_p)
            usage = SimpleNamespace(prompt_tokens=2000, prompt_cache_hit_tokens=1000, completion_tokens=100, total_tokens=2100)
            tr.record("nav", usage, latency_s=1.2)
            # uncached 1000 * 1.0 + cached 1000 * 0.2 + out 100 * 2.0 = 1400 / 1e6 = 0.0014 CNY
            self.assertAlmostEqual(tr.session.estimated_cost, 0.0014, places=6)
            self.assertIn("预估费用", tr.format_session_summary())
            self.assertIn("deepseek-flash", UsageTracker.format_history_summary(log_p))

    def test_locked_assist_skips_team_check_in_runner(self) -> None:
        # Simulate Assist -> Team Confirm -> Battle Result (1 quest) without any servant verification!
        def make_screen(tmpl_path: Path, x: int, y: int) -> np.ndarray:
            c = np.zeros((1080, 1920, 3), dtype=np.uint8)
            t = imread_unicode(tmpl_path)
            assert t is not None
            c[y:y + t.shape[0], x:x + t.shape[1]] = t
            return c

        screens = [
            make_screen(self.vision.bpath("listupdatebtn.png"), 1350, 165),
            make_screen(self.vision.bpath("start_battle.png"), 1660, 960),
            make_screen(self.vision.bpath("next.png"), 1550, 930),
        ]
        dev = MockDevice(screens)
        self.cfg.ai.enabled = False
        self.cfg.gameplay.max_quests = 1
        from ai_agent import FGOAIAgent
        runner = InterludeRunner(dev, self.vision, FGOAIAgent(self.cfg.ai), self.cfg)
        runner._in_battle = True  # So BATTLE_RESULT increments completed_quests to 1 and exits cleanly
        runner.run()
        self.assertEqual(runner.completed_quests, 1)
        self.assertEqual(len(dev.actions), 3)  # Click assist -> Click start -> Click next

    def test_bbc_script_and_motion_gate(self) -> None:
        from battle_engine import load_bbc_script
        from vision import frame_diff_score, is_transition_frame

        bbc = load_bbc_script(self.cfg)
        self.assertIsNotNone(bbc)
        self.assertIn("round1_turn0_skill", bbc)
        self.assertIn("round1_turn0_np", bbc)

        black = np.zeros((1080, 1920, 3), dtype=np.uint8)
        white = np.full((1080, 1920, 3), 252, dtype=np.uint8)
        self.assertTrue(is_transition_frame(black))
        self.assertTrue(is_transition_frame(white))
        self.assertEqual(self.vision.detect_scene(black)[0], Scene.LOADING)
        self.assertEqual(self.vision.detect_scene(white)[0], Scene.LOADING)

        # Static vs animating frame diff
        self.assertLess(frame_diff_score(black, black), 0.1)
        self.assertGreater(frame_diff_score(black, white), 200.0)

    def test_team_confirm_streak_escalates_to_formation_ai(self) -> None:
        # Simulate clicking start_battle 3 times while blocked by a "编制限制" popup
        c = np.zeros((1080, 1920, 3), dtype=np.uint8)
        t = imread_unicode(self.vision.bpath("start_battle.png"))
        assert t is not None
        c[960:960 + t.shape[0], 1660:1660 + t.shape[1]] = t
        dev = MockDevice([c, c, c, c])

        class FakeAI:
            is_ready = True
            def __init__(self):
                self.formation_calls = 0
            def resolve_formation_restriction(self, screen, hist):
                self.formation_calls += 1
                return {"action": "give_up", "reason": "test stop"}

        fake_ai = FakeAI()
        runner = InterludeRunner(dev, self.vision, fake_ai, self.cfg)
        runner.run()
        self.assertEqual(fake_ai.formation_calls, 1)
        self.assertTrue(runner._resolving_formation)

    def test_bbc_dialog_classifier_and_single_handoff(self) -> None:
        from bbc_supervisor import classify_bbc_dialog

        self.assertEqual(classify_bbc_dialog("队伍配置错误！", "队伍和游戏中不符"), ("takeover", "cancel"))
        self.assertEqual(classify_bbc_dialog("脚本停止！", "编制限制！需手动编制队伍。"), ("takeover", "ok"))
        self.assertEqual(classify_bbc_dialog("脚本停止！", "等待目标图像超时"), ("takeover", "ok"))
        # Real BBChannel error dialog prepends "页面0任务结束!" BEFORE the traceback/timeout!
        self.assertEqual(
            classify_bbc_dialog(
                "脚本停止！",
                "页面0任务结束!\n等待目标图像超时:\nTraceback (most recent call last):\nerrors.WaitTimeOut: out of time",
            ),
            ("takeover", "ok"),
        )
        self.assertEqual(classify_bbc_dialog("脚本停止！", "该助战不存在，脚本已停止"), ("takeover", "ok"))
        self.assertEqual(classify_bbc_dialog("警告", "该支援角色不存在。"), ("takeover", "ok"))
        self.assertEqual(classify_bbc_dialog("任务结束！", "已完成设定次数刷本任务！"), ("intentional_stop", "ignore"))
        self.assertEqual(classify_bbc_dialog("脚本停止！", "从者羁绊满级大于等于10级"), ("intentional_stop", "ignore"))

        # Test single-quest handoff: Story skip -> Assist Select => hands back right at BBC-compatible stage!
        def make_screen(tmpl_path: Path, x: int, y: int) -> np.ndarray:
            c = np.zeros((1080, 1920, 3), dtype=np.uint8)
            t = imread_unicode(tmpl_path)
            assert t is not None
            c[y:y + t.shape[0], x:x + t.shape[1]] = t
            return c

        screens = [
            make_screen(self.vision.bpath("needSkip1.png"), 1720, 40),
            make_screen(self.vision.bpath("listupdatebtn.png"), 1350, 165),
        ]
        dev = MockDevice(screens)
        self.cfg.ai.enabled = False
        from ai_agent import FGOAIAgent
        runner = InterludeRunner(dev, self.vision, FGOAIAgent(self.cfg.ai), self.cfg)
        outcome = runner.run_single_handoff(max_minutes=1.0)
        self.assertEqual(outcome, "handed_back")

    def test_support_missing_modal_detection_and_zero_token_exit(self) -> None:
        # Synthetic '该支援角色不存在。[退出]' translucent modal over dark '小贴士' loading screen
        modal = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # Translucent blue modal body (BGR: high B, low R)
        modal[120:900, 260:1660] = (180, 110, 60)
        # Centered white [退出] button pill + dark '退出' text block inside
        modal[808:882, 790:1130] = (235, 235, 235)
        modal[822:868, 920:1000] = (25, 25, 25)

        sc, m = self.vision.detect_scene(modal)
        self.assertEqual(sc, Scene.SUPPORT_MISSING)
        self.assertTrue(m.found)
        self.assertGreater(m.center[0], 900)
        self.assertLess(m.center[0], 1020)

        # Real captured screenshot from debug_logs (if present) must also match SUPPORT_MISSING
        real_pos = APP_DIR / "debug_logs" / "20261126_162156_nav.jpg"
        if real_pos.is_file():
            img_pos = imread_unicode(real_pos)
            assert img_pos is not None
            self.assertEqual(self.vision.detect_scene(img_pos)[0], Scene.SUPPORT_MISSING)

        # Normal loading screen (tips.png over dark background, NO white [退出] button) must stay LOADING
        normal_load = np.zeros((1080, 1920, 3), dtype=np.uint8)
        t_tips = imread_unicode(self.vision.bpath("tips.png"))
        assert t_tips is not None
        normal_load[180:180 + t_tips.shape[0], 850:850 + t_tips.shape[1]] = t_tips
        self.assertEqual(self.vision.detect_scene(normal_load)[0], Scene.LOADING)

        # InterludeRunner should click [退出] at 0 Token when encountering SUPPORT_MISSING
        story_screen = np.zeros((1080, 1920, 3), dtype=np.uint8)
        t_skip = imread_unicode(self.vision.bpath("needSkip1.png"))
        assert t_skip is not None
        story_screen[40:40 + t_skip.shape[0], 1720:1720 + t_skip.shape[1]] = t_skip

        assist_screen = np.zeros((1080, 1920, 3), dtype=np.uint8)
        t_upd = imread_unicode(self.vision.bpath("listupdatebtn.png"))
        assert t_upd is not None
        assist_screen[165:165 + t_upd.shape[0], 1350:1350 + t_upd.shape[1]] = t_upd

        dev = MockDevice([modal, story_screen, assist_screen])
        self.cfg.ai.enabled = False
        from ai_agent import FGOAIAgent
        runner = InterludeRunner(dev, self.vision, FGOAIAgent(self.cfg.ai), self.cfg)
        outcome = runner.run_single_handoff(max_minutes=1.0)
        self.assertEqual(outcome, "handed_back")
        touch_actions = [a[1] for a in dev.actions if a[0] == "touch"]
        self.assertGreaterEqual(len(touch_actions), 1)
        self.assertTrue(790 <= touch_actions[0][0] <= 1130 and 800 <= touch_actions[0][1] <= 890)

    def test_interlude_guard_intercepts_run_again_and_chapter_stage(self) -> None:
        from bbc_supervisor import BBCSupervisor
        from ai_agent import FGOAIAgent

        def make_screen(tmpl_path: Path, x: int, y: int) -> np.ndarray:
            c = np.zeros((1080, 1920, 3), dtype=np.uint8)
            t = imread_unicode(tmpl_path)
            assert t is not None
            c[y:y + t.shape[0], x:x + t.shape[1]] = t
            return c

        run_again_scr = make_screen(self.vision.bpath("run_again.png"), 1150, 800)
        goto_inter_scr = make_screen(self.vision.ipath("gotoInterlude.png"), 30, 120)
        goto_stage_scr = make_screen(self.vision.ipath("gotoStage.png"), 1200, 320)
        assist_scr = make_screen(self.vision.bpath("listupdatebtn.png"), 1350, 165)

        # 1. Proactive peek catches RUN_AGAIN & gotoInterlude when interlude_guard=True
        sup = BBCSupervisor(self.cfg, preempt_stuck_s=16.0)
        sup.interlude_guard = True
        sup.device = MockDevice([run_again_scr, goto_inter_scr, run_again_scr])

        sup._last_peek_time = 0.0
        r1 = sup._proactive_fgo_peek()
        self.assertIsNotNone(r1)
        self.assertTrue(r1.startswith("interlude_guard:"))

        sup._last_peek_time = 0.0
        r2 = sup._proactive_fgo_peek()
        self.assertIsNotNone(r2)
        self.assertTrue(r2.startswith("interlude_guard:"))

        # When interlude_guard=False (e.g. normal Event/QP farming), RUN_AGAIN must NOT be intercepted!
        sup.interlude_guard = False
        sup._last_peek_time = 0.0
        r3 = sup._proactive_fgo_peek()
        self.assertIsNone(r3)

        # 2. handback_on_next_assist closes RUN_AGAIN (left button), clicks gotoStage, and hands back at ASSIST_SELECT!
        dev = MockDevice([run_again_scr, goto_stage_scr, assist_scr])
        self.cfg.ai.enabled = False
        runner = InterludeRunner(dev, self.vision, FGOAIAgent(self.cfg.ai), self.cfg)
        outcome = runner.run_single_handoff(max_minutes=1.0, handback_on_next_assist=True, interlude_guard=True)
        self.assertEqual(outcome, "handed_back")
        touches = [a[1] for a in dev.actions if a[0] == "touch"]
        self.assertGreaterEqual(len(touches), 2)
        # First click must be BTN_RUN_AGAIN_CLOSE (left '关闭' button around x=510..750, NOT right '连续出击'!)
        self.assertTrue(500 <= touches[0][0] <= 760 and 805 <= touches[0][1] <= 895)

    def test_stage_banner_color_classifier_brown_vs_green(self) -> None:
        from vision import classify_stage_top_quest

        # Synthetic brown Interlude banner at slot 0 (BGR: B=40, G=95, R=155 -> warm brown + cream body)
        brown_scr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        brown_scr[170:260, 1100:1700] = (40, 95, 155)
        brown_scr[260:360, 1100:1700] = (170, 185, 195)
        self.assertEqual(classify_stage_top_quest(brown_scr), "interlude")

        # Synthetic green Free Quest banner at slot 0 (BGR: B=60, G=140, R=35 -> emerald green + cream body)
        green_scr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        green_scr[170:260, 1100:1700] = (60, 140, 35)
        green_scr[260:360, 1100:1700] = (170, 185, 195)
        self.assertEqual(classify_stage_top_quest(green_scr), "free_quest")

        # Empty dark map background -> unknown (no false positive!)
        empty_scr = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        self.assertEqual(classify_stage_top_quest(empty_scr), "unknown")

        # Validate on real captured screenshots in debug_logs if present
        real_interlude = APP_DIR / "debug_logs" / "20261126_204220_nav.jpg"
        if real_interlude.is_file():
            img = imread_unicode(real_interlude)
            assert img is not None
            self.assertEqual(classify_stage_top_quest(img), "interlude")

        real_free = APP_DIR / "debug_logs" / "20261126_203650_nav.jpg"
        if real_free.is_file():
            img = imread_unicode(real_free)
            assert img is not None
            self.assertEqual(classify_stage_top_quest(img), "free_quest")

    def test_high_diff_mooncell_parser_and_defeat_tactical_retry(self) -> None:
        from guide_lookup import clean_wikitext, extract_matching_quest_section

        sample_wiki = (
            "[[分类:幕间物语关卡]]\n"
            "==幕间物语==\n"
            "===幕间物语1===\n"
            "{{关卡配置\n"
            "|名称cn=由神创造，由人编织，回归泥土 Ⅰ\n"
            "|二2敌人2={{敌人3|伊什塔尔||弓|90|153615}}\n"
            "|二战斗效果=[[伊什塔尔]]登场时发动技能'''我才没有死要面子啦！'''<br/>自身攻击力提升50%(5回合)\n"
            "}}\n"
            "===幕间物语2===\n"
            "{{关卡配置\n"
            "|名称cn=由神创造，由人编织，回归泥土 Ⅱ\n"
            "|一1敌人1={{敌人2|恩奇都|虚影|枪|90|250000}}\n"
            "|一战斗效果=开场赋予自身无敌(3次)\n"
            "}}\n"
        )
        sec = extract_matching_quest_section(sample_wiki, quest_title="由神创造，由人编织，回归泥土 Ⅱ")
        self.assertIn("无敌(3次)", sec)
        self.assertIn("恩奇都(虚影)", sec)
        self.assertNotIn("我才没有死要面子啦", sec)
        self.assertNotIn("{{敌人", clean_wikitext(sample_wiki))

        # Test defeat -> retreat -> Mooncell guide lookup -> Tactical AI Turn 1 -> max_fail_retries pause
        dev = MockDevice([np.zeros((1080, 1920, 3), dtype=np.uint8)])

        class FakeGuideAI:
            is_ready = True
            def __init__(self):
                self.battle_guides_received: List[str] = []
            def identify_high_diff_context(self, screen, recent_quest_hint=""):
                return {"servant_name": "恩奇都", "quest_title": "由神创造，由人编织，回归泥土 Ⅱ", "enemies": "恩奇都", "observed_gimmicks": "无敌3次"}
            def synthesize_tactical_guide(self, quest_info, wiki_text, battle_screen=None):
                return "敌方有3次无敌，前3下平A破无敌再开宝具，留回避防满气槽。"
            def decide_battle_turn(self, screen, state, cards=None, guide_brief="", battle_history=None, turn_number=1):
                self.battle_guides_received.append(guide_brief)
                return {"target_enemy": 1, "skills": [], "master_skills": [], "use_np_slots": [], "prefer_color": "A", "reason": "先平A破无敌"}

        fake_ai = FakeGuideAI()
        self.cfg.gameplay.high_diff_guide_on_fail = True
        self.cfg.gameplay.max_fail_retries = 1
        runner = InterludeRunner(dev, self.vision, fake_ai, self.cfg)
        runner.guide_client.lookup_interlude_guide = lambda servant_name="", quest_title="": sec
        runner._in_battle = True

        # 1st defeat -> clicks retreat, fetches guide, activates tactical mode, continues retrying
        cont = runner._handle_ai_action({"action": "retreat", "x": 560, "y": 860, "reason": "全员退场点击撤退"})
        self.assertTrue(cont)
        self.assertEqual(runner._quest_fail_count, 1)
        self.assertIn("无敌", runner.battle.tactical_guide_brief)

        # Next battle turn uses Tactical AI with the guide brief even when battle_ai_from_turn == 0
        self.cfg.ai.battle_ai_from_turn = 0
        battle_scr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        runner.battle.execute_battle_turn(battle_scr)
        self.assertEqual(len(fake_ai.battle_guides_received), 1)
        self.assertIn("无敌", fake_ai.battle_guides_received[0])

        # 2nd defeat exceeds max_fail_retries=1 -> pauses cleanly!
        runner._in_battle = True
        cont2 = runner._handle_ai_action({"action": "retreat", "x": 560, "y": 860, "reason": "再次战败撤退"})
        self.assertFalse(cont2)
        self.assertTrue(runner._high_diff_paused)

    def test_topmost_interlude_priority_over_lower_slots_and_goto_stage(self) -> None:
        from bbc_supervisor import BBCSupervisor
        from ai_agent import FGOAIAgent

        t_menu = imread_unicode(self.vision.bpath("menu.png"))
        t_ap = imread_unicode(self.vision.bpath("AP.png"))
        t_gs = imread_unicode(self.vision.ipath("gotoStage.png"))
        t_upd = imread_unicode(self.vision.bpath("listupdatebtn.png"))
        assert t_menu is not None and t_ap is not None and t_gs is not None and t_upd is not None

        # Synthetic Interlude master list:
        # Slot 0 (y=175..385): direct-enter brown Interlude with AP.png
        # Slot 1 (y=460..670): brown Interlude with gotoStage.png (MUST NOT skip Slot 0!)
        master_scr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        master_scr[930:930 + t_menu.shape[0], 1700:1700 + t_menu.shape[1]] = t_menu
        master_scr[175:265, 1100:1700] = (40, 95, 155)
        master_scr[265:385, 1100:1700] = (140, 155, 165)
        master_scr[320:320 + t_ap.shape[0], 1160:1160 + t_ap.shape[1]] = t_ap
        master_scr[460:550, 1100:1700] = (40, 95, 155)
        master_scr[550:670, 1100:1700] = (140, 155, 165)
        master_scr[560:560 + t_gs.shape[0], 1220:1220 + t_gs.shape[1]] = t_gs

        entry = self.vision.find_topmost_interlude_entry(master_scr)
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertEqual(entry[0], "direct")
        self.assertLess(entry[1][1], 400)

        # Brown non-Interlude banner WITHOUT AP.png or gotoStage.png (e.g. 主线记录1 Solomon) -> None!
        solomon_scr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        solomon_scr[930:930 + t_menu.shape[0], 1700:1700 + t_menu.shape[1]] = t_menu
        solomon_scr[190:290, 1100:1700] = (40, 95, 155)
        self.assertIsNone(self.vision.find_topmost_interlude_entry(solomon_scr))

        # Runner must click Slot 0 (y < 400), NOT Slot 1's gotoStage.png (y > 500), and hand back at ASSIST_SELECT!
        assist_scr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        assist_scr[165:165 + t_upd.shape[0], 1350:1350 + t_upd.shape[1]] = t_upd
        dev = MockDevice([master_scr, assist_scr])
        self.cfg.ai.enabled = False
        runner = InterludeRunner(dev, self.vision, FGOAIAgent(self.cfg.ai), self.cfg)
        outcome = runner.run_single_handoff(max_minutes=1.0, handback_on_next_assist=True, interlude_guard=True)
        self.assertEqual(outcome, "handed_back")
        touches = [a[1] for a in dev.actions if a[0] == "touch"]
        self.assertEqual(len(touches), 1)
        self.assertLess(touches[0][1], 400)

        # BBCSupervisor proactive peek intercepts Interlude master list when interlude_guard=True
        sup = BBCSupervisor(self.cfg, preempt_stuck_s=16.0)
        sup.interlude_guard = True
        sup.device = MockDevice([master_scr])
        sup._last_peek_time = 0.0
        reason = sup._proactive_fgo_peek()
        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertTrue(reason.startswith("interlude_guard:"))

        # Real screenshot with Diarmuid direct at Slot 0 above Vlad gotoStage at Slot 1
        real_mixed = APP_DIR / "debug_logs" / "20261126_163532_nav.jpg"
        if real_mixed.is_file():
            img = imread_unicode(real_mixed)
            assert img is not None
            res = self.vision.find_topmost_interlude_entry(img)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res[0], "direct")
            self.assertLess(res[1][1], 420)

    def test_mumu_ipc_auto_reconnect_on_rpc_error(self) -> None:
        import ctypes
        from device import MuMuDevice

        class FakeMuMuDll:
            def __init__(self) -> None:
                self.next_handle = 1
                self.stale_handles: set = set()
                self.disconnected: List[int] = []

            def nemu_connect(self, _path: str, _idx: int) -> int:
                h = self.next_handle
                self.next_handle += 1
                return h

            def nemu_disconnect(self, h: int) -> None:
                self.disconnected.append(h)

            def nemu_get_display_id(self, _h: int, _pkg: bytes, _flag: int) -> int:
                return 0

            def nemu_capture_display(self, h: int, _did: int, buf_size: int, w_ptr, h_ptr, buf) -> int:
                if h in self.stale_handles:
                    return 1  # simulate RPC 1722 stale handle
                w_ptr._obj.value = 16
                h_ptr._obj.value = 8
                if buf_size > 0 and buf is not None:
                    ctypes.memset(buf, 128, buf_size)
                return 0

            def nemu_input_event_touch_down(self, h: int, _did: int, _x: int, _y: int) -> int:
                return 1 if h in self.stale_handles else 0

            def nemu_input_event_touch_up(self, _h: int, _did: int) -> int:
                return 0

        dev = MuMuDevice(install_path=".", emulator_index=0)
        fake = FakeMuMuDll()
        dev._dll = fake
        dev._bind_handle_and_buffer()
        self.assertEqual(dev._handle, 1)

        # Simulate MuMu restart making handle 1 return rpc error 1722 (ret=1)
        fake.stale_handles.add(1)
        frame = dev.raw_snapshot()
        self.assertEqual(frame.shape, (8, 16, 3))
        self.assertEqual(dev._handle, 2)
        self.assertIn(1, fake.disconnected)

    def test_ai_battle_analysis_on_bbc_fallback_and_zero_np_guard(self) -> None:
        from battle_engine import AdaptiveBattleEngine
        from vision import BattleState, CardInfo

        class FakeTacticalAI:
            is_ready = True
            def __init__(self) -> None:
                self.calls: List[dict] = []
            def decide_battle_turn(self, screen, state, cards=None, guide_brief="", battle_history=None, turn_number=1):
                self.calls.append({"turn": turn_number, "wave": state.wave, "history": list(battle_history or [])})
                return {
                    "target_enemy": 2,
                    "skills": [[1, 1]],
                    "master_skills": [],
                    "use_np_slots": [],  # intentionally hold NP!
                    "prefer_color": "A",
                    "reason": "单挑首回合先开自充，保留宝具留给Boss面",
                }

        # Synthetic BATTLE_MAIN & BATTLE_CARDS screens
        t_atk = imread_unicode(self.vision.bpath("attack.png"))
        t_back = imread_unicode(self.vision.bpath("back.png"))
        assert t_atk is not None and t_back is not None
        main_scr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        main_scr[920:920 + t_atk.shape[0], 1640:1640 + t_atk.shape[1]] = t_atk
        card_scr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        card_scr[950:950 + t_back.shape[0], 1680:1680 + t_back.shape[1]] = t_back

        # 1. Solo battle (alive=[True, False, False]) skips BBC script and invokes AI tactical analysis!
        dev = MockDevice([main_scr, main_scr, main_scr, main_scr, card_scr, card_scr])
        fake_ai = FakeTacticalAI()
        self.cfg.ai.ai_battle_on_fallback = True
        self.cfg.ai.battle_ai_from_turn = 0
        eng = AdaptiveBattleEngine(dev, self.vision, fake_ai, self.cfg)

        solo_state = BattleState(wave=1, total_waves=2, alive=[True, False, False], np_values=[100, 0, 0], skills_ready=[True, True, True] + [False] * 6)
        orig_perceive = self.vision.perceive_battle_main
        self.vision.perceive_battle_main = lambda _s: solo_state
        try:
            eng.execute_battle_turn(main_scr)
        finally:
            self.vision.perceive_battle_main = orig_perceive

        self.assertEqual(len(fake_ai.calls), 1)
        self.assertEqual(len(eng._battle_history), 1)
        # AI chose target_enemy=2 -> ENEMY_POS[1] = (512, 58) must be clicked, and only 1 skill (#1) instead of mashing #2/#3!
        touches = [a[1] for a in dev.actions if a[0] == "touch"]
        self.assertTrue(any(abs(x - 512) <= 10 and abs(y - 58) <= 10 for x, y in touches))

        # 2. Zero-NP guard: NP=[0, 22, 0] must NEVER click NP cards even if visual detector returns True!
        dev2 = MockDevice([card_scr])
        eng2 = AdaptiveBattleEngine(dev2, self.vision, fake_ai, self.cfg)
        zero_state = BattleState(wave=1, total_waves=1, alive=[True, True, True], np_values=[0, 22, 0], skills_ready=[False] * 9)
        orig_cards = self.vision.perceive_command_cards
        self.vision.perceive_command_cards = lambda _s: (
            [CardInfo(index=i, color="B", advantage=0, crit_star=0, sealed=False, servant_cluster=i) for i in range(5)],
            [True, True, True],  # simulate false-positive visual NP ready!
        )
        try:
            eng2.execute_card_selection(card_scr, state=zero_state, ai_plan=None)
        finally:
            self.vision.perceive_command_cards = orig_cards
        np_clicks = [pt for _, pt in dev2.actions if pt[1] < 450]
        self.assertEqual(len(np_clicks), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
