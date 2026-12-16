"""Configuration loader and defaults for AI Interlude Farmer."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


APP_DIR = Path(__file__).resolve().parent
BBC_ROOT = APP_DIR.parent
DEFAULT_CONFIG_PATH = APP_DIR / "config.json"


@dataclass
class AIConfig:
    enabled: bool = True
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    timeout: float = 30.0
    max_calls_per_hour: int = 120
    # Hard budget limit (in price_currency, default ¥2.00); pauses AI calls if cumulative cost reaches this cap
    max_budget: float = 2.0
    # Turn number (1-indexed) at which to consult VLM in battle; 0 = only on fallback/tactical turns
    battle_ai_from_turn: int = 0
    # When BBC native script does not apply (locked NPC / solo / formation change / extra boss turns),
    # automatically invoke AI tactical battle analysis instead of blindly mashing all skills
    ai_battle_on_fallback: bool = True
    # Seconds a screen must remain STATIC (unchanged) in UNKNOWN state before invoking VLM fallback
    stuck_seconds_for_ai: float = 6.0
    # Downsampled mean pixel diff below which two frames are considered static (not animating)
    static_diff_threshold: float = 3.0
    save_debug_images: bool = True
    # Optional custom pricing per 1M tokens (leave None to use built-in model presets)
    price_currency: str = ""  # e.g. "CNY" or "USD"; empty -> auto by model
    input_price_per_1m: Optional[float] = None
    cached_input_price_per_1m: Optional[float] = None
    output_price_per_1m: Optional[float] = None

    def resolved_api_key(self) -> str:
        if self.api_key and not self.api_key.startswith("YOUR_"):
            return self.api_key.strip()
        for env_name in ("FGO_AI_API_KEY", "AI_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return ""

    @property
    def is_ready(self) -> bool:
        return self.enabled and bool(self.resolved_api_key())


@dataclass
class DeviceConfig:
    backend: str = "auto"  # "auto" (prefer MuMu IPC ~17ms, fallback Raw ADB), "mumu", or "adb"
    adb_serial: str = "127.0.0.1:7555"
    adb_path: str = ""  # Empty -> auto-detect BBChannel bundled adb
    mumu_install_path: str = ""  # Empty -> auto-detect running MuMu12/MuMu5 directory
    mumu_index: int = 0
    mumu_pkg: str = "com.bilibili.fatego"
    touch_jitter_px: int = 6
    action_delay: float = 0.12


@dataclass
class GameplayConfig:
    server: str = "CH"  # "CH", "JP", "CNTW"
    # Optional path to BBChannel script json (e.g. "../scripts_settings.json" or "../settings/xxx.json").
    # When set, normal battles execute BBC's scripted skill/NP sequence first (0 Token),
    # and automatically fall back to adaptive combat on locked NPC / solo / extra turns!
    bbc_script_path: str = "../scripts_settings.json"
    bbc_script_page: str = "page0"
    max_quests: int = 0  # 0 = unlimited
    eat_apple: bool = True
    apple_priority: List[str] = field(default_factory=lambda: ["blue", "copper", "silver", "gold"])
    # 1-indexed frontline servant slots preferred as target for single-target buffs/NP charge
    prefer_dps_slots: List[int] = field(default_factory=lambda: [1, 2])
    # Cast skills of all frontline servants (including locked NPC in slot 3)
    cast_npc_skills: bool = True
    use_master_skills: bool = True
    # Only cast master skills on final wave or turn >= 2
    master_skill_final_wave_only: bool = True
    # Prefer saving NP when wave < total_waves and enemies look weak? (False = burst fast)
    burst_all_np: bool = True
    # Avoid clicking enemy/friend request accept
    decline_friend_request: bool = True
    # Interlude anti-Free-Quest guard: intercepts RUN_AGAIN ("连续出击") & chapter stage maps
    # so BBChannel never accidentally farms normal Free Quests in a loop while clearing Interludes
    interlude_guard: bool = True
    # High-difficulty Interlude guide lookup: after failing a battle once (retreat, NEVER spend SQ!),
    # fetch Mooncell (fgo.wiki) walkthrough & switch to turn-by-turn Tactical AI for that quest
    high_diff_guide_on_fail: bool = True
    guide_wiki_url: str = "https://fgo.wiki/api.php"
    max_fail_retries: int = 2
    # Auto-build team from scratch on '编制限制' (Formation Restriction) popups using servant portrait matching:
    # places the required restricted servant first, then fills up to `fallback_team_count` (default 4) empty slots
    # from custom images in `fallback_servants_dir` and/or servant names in `fallback_team_servants` (via assets/servantface).
    auto_build_restricted_team: bool = True
    fallback_team_count: int = 4
    fallback_servants_dir: str = "fallback_servants"
    fallback_team_servants: List[str] = field(default_factory=list)
    loop_interval: float = 0.30


@dataclass
class AppConfig:
    device: DeviceConfig = field(default_factory=DeviceConfig)
    gameplay: GameplayConfig = field(default_factory=GameplayConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    bbc_root: str = str(BBC_ROOT)

    def assets_dir(self) -> Path:
        return Path(self.bbc_root) / "assets"

    def resolve_adb_path(self) -> str:
        if self.device.adb_path and Path(self.device.adb_path).is_file():
            return self.device.adb_path
        candidates = [
            Path(self.bbc_root) / "adb" / "33.0.2" / "adb.exe",
            Path(self.bbc_root) / "adb" / "airtest_adb" / "adb.exe",
            Path(self.bbc_root) / "adb" / "leidian_adb" / "adb.exe",
            Path(self.bbc_root) / "adb" / "nox_adb" / "adb.exe",
        ]
        for c in candidates:
            if c.is_file():
                return str(c)
        return "adb"


def load_config(path: Optional[Path] = None) -> AppConfig:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg = AppConfig()
    if not cfg_path.is_file():
        return cfg

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw.get("bbc_root"), str) and raw["bbc_root"].strip():
        raw_root = Path(raw["bbc_root"].strip())
        if not raw_root.is_absolute():
            raw_root = (cfg_path.resolve().parent / raw_root).resolve()
        cfg.bbc_root = str(raw_root)

    for section_name, section_obj in (
        ("device", cfg.device),
        ("gameplay", cfg.gameplay),
        ("ai", cfg.ai),
    ):
        sec = raw.get(section_name)
        if isinstance(sec, dict):
            for k, v in sec.items():
                if hasattr(section_obj, k):
                    setattr(section_obj, k, v)
    return cfg


def save_default_config(path: Path) -> None:
    cfg = AppConfig()
    data = {
        "bbc_root": "..",
        "device": {
            "backend": cfg.device.backend,
            "adb_serial": cfg.device.adb_serial,
            "adb_path": "",
            "mumu_install_path": "",
            "mumu_index": cfg.device.mumu_index,
            "mumu_pkg": cfg.device.mumu_pkg,
            "touch_jitter_px": cfg.device.touch_jitter_px,
            "action_delay": cfg.device.action_delay,
        },
        "gameplay": {
            "server": cfg.gameplay.server,
            "bbc_script_path": cfg.gameplay.bbc_script_path,
            "bbc_script_page": cfg.gameplay.bbc_script_page,
            "max_quests": cfg.gameplay.max_quests,
            "eat_apple": cfg.gameplay.eat_apple,
            "apple_priority": cfg.gameplay.apple_priority,
            "prefer_dps_slots": cfg.gameplay.prefer_dps_slots,
            "cast_npc_skills": cfg.gameplay.cast_npc_skills,
            "use_master_skills": cfg.gameplay.use_master_skills,
            "master_skill_final_wave_only": cfg.gameplay.master_skill_final_wave_only,
            "burst_all_np": cfg.gameplay.burst_all_np,
            "decline_friend_request": cfg.gameplay.decline_friend_request,
            "interlude_guard": cfg.gameplay.interlude_guard,
            "high_diff_guide_on_fail": cfg.gameplay.high_diff_guide_on_fail,
            "guide_wiki_url": cfg.gameplay.guide_wiki_url,
            "max_fail_retries": cfg.gameplay.max_fail_retries,
            "auto_build_restricted_team": cfg.gameplay.auto_build_restricted_team,
            "fallback_team_count": cfg.gameplay.fallback_team_count,
            "fallback_servants_dir": cfg.gameplay.fallback_servants_dir,
            "fallback_team_servants": cfg.gameplay.fallback_team_servants,
            "loop_interval": cfg.gameplay.loop_interval,
        },
        "ai": {
            "enabled": cfg.ai.enabled,
            "base_url": "https://api.deepseek.com",
            "api_key": "YOUR_API_KEY_OR_SET_ENV_FGO_AI_API_KEY",
            "model": "deepseek-flash",
            "timeout": cfg.ai.timeout,
            "max_calls_per_hour": cfg.ai.max_calls_per_hour,
            "max_budget": cfg.ai.max_budget,
            "battle_ai_from_turn": cfg.ai.battle_ai_from_turn,
            "stuck_seconds_for_ai": cfg.ai.stuck_seconds_for_ai,
            "static_diff_threshold": cfg.ai.static_diff_threshold,
            "save_debug_images": cfg.ai.save_debug_images,
            "price_currency": "",
            "input_price_per_1m": None,
            "cached_input_price_per_1m": None,
            "output_price_per_1m": None,
        },
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8")
