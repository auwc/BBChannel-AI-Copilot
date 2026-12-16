"""CLI entrypoint for FGO AI Interlude Farmer."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure sibling imports work regardless of CWD
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

from ai_agent import FGOAIAgent, UsageTracker
from battle_engine import InterludeRunner
from config import APP_DIR, DEFAULT_CONFIG_PATH, load_config, save_default_config
from device import create_device
from vision import Scene, VisionEngine


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    log_dir = APP_DIR / "debug_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    live_log = log_dir / "farmer_live.log"
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(live_log, mode="a", encoding="utf-8"),
        ],
    )
    # Silence noisy HTTP logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FGO AI 幕间物语自动连刷工具（免从者校验 + 锁助战自适应 + VLM 脱困）")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="配置文件路径 (默认 ai_interlude/config.json)")
    p.add_argument("--serial", type=str, default="", help="覆盖 ADB 端口，例如 127.0.0.1:7555")
    p.add_argument("--no-ai", action="store_true", help="禁用大模型 VLM，仅用本地自适应规则模式（已支持锁 NPC 助战和免队伍校验）")
    p.add_argument("--no-auto-team", action="store_true", help="禁用编制限制时的 0-Token 肖像自动从零组队（改由 VLM 处理）")
    p.add_argument("--dry-run", action="store_true", help="只识图并打印计划操作，不实际点击设备")
    p.add_argument("--check", action="store_true", help="测试连接：截取一帧画面保存到 test_screen.png 并打印当前识别结果")
    p.add_argument("--usage", action="store_true", help="查看历史累计 Token 消耗与预估费用（不连接模拟器）")
    p.add_argument("--max-quests", type=int, default=-1, help="最大完成战斗场数（0=不限）")
    p.add_argument("--tactical", type=str, default="", help="手动指定高难幕间从者名（如 '恩奇都'），预先拉取 Mooncell 攻略并从 T1 启用 AI 战术接管")
    p.add_argument("-v", "--verbose", action="store_true", help="输出详细调试日志")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(verbose=args.verbose)
    log = logging.getLogger("fgo_ai.main")

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        save_default_config(cfg_path)
        log.info("已生成默认配置文件: %s", cfg_path)

    cfg = load_config(cfg_path)
    if args.serial:
        cfg.device.adb_serial = args.serial
    if args.no_ai:
        cfg.ai.enabled = False
    if args.no_auto_team:
        cfg.gameplay.auto_build_restricted_team = False
    if args.max_quests >= 0:
        cfg.gameplay.max_quests = args.max_quests

    if args.usage:
        print(UsageTracker.format_history_summary(APP_DIR / "debug_logs" / "usage_history.jsonl"))
        return 0

    vision = VisionEngine(cfg.assets_dir(), server=cfg.gameplay.server)
    ai = FGOAIAgent(cfg.ai)

    device = create_device(cfg, dry_run=args.dry_run)
    try:
        if args.check:
            scr = device.snapshot()
            out_path = APP_DIR / "test_screen.png"
            ok, buf = cv2.imencode(".png", scr)
            if ok:
                out_path.write_bytes(buf.tobytes())
            scene, m = vision.detect_scene(scr)
            log.info("✅ 连接测试成功！归一化截图已保存: %s", out_path)
            log.info("当前识别场景: %s (置信度=%.3f, 位置=%s)", scene.value, m.score, m.center)
            if scene == Scene.BATTLE_MAIN:
                st = vision.perceive_battle_main(scr)
                log.info("战斗状态感知: %s", st.summary_dict())
            elif scene == Scene.BATTLE_CARDS:
                cards, nps = vision.perceive_command_cards(scr)
                log.info("选卡界面感知: NP可用=%s | 手牌=%s", nps, cards)
            return 0

        runner = InterludeRunner(device, vision, ai, cfg)
        if args.tactical:
            runner.preload_tactical_guide(args.tactical)
        runner.run()
        return 0
    except KeyboardInterrupt:
        log.info("收到 Ctrl+C，已安全停止。")
        return 0
    finally:
        if ai.tracker.session.calls > 0:
            print("\n" + ai.format_usage_summary())
        device.close()


if __name__ == "__main__":
    raise SystemExit(main())
