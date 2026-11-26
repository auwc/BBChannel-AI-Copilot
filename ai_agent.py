"""Vision-Language Model (VLM) fallback & tactical decision agent (OpenAI-compatible)."""
from __future__ import annotations

import base64
import json
import logging
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from openai import OpenAI

from config import AIConfig, APP_DIR
from vision import BattleState, CardInfo

log = logging.getLogger("fgo_ai.agent")


# Built-in reference unit prices per 1M tokens: (currency, input, cached_input, output)
# Users can override exact rates in config.json via input_price_per_1m / output_price_per_1m.
MODEL_PRICE_PRESETS: List[Tuple[str, Tuple[str, float, float, float]]] = [
    ("deepseek-flash", ("CNY", 1.0, 0.2, 2.0)),
    ("deepseek-chat", ("CNY", 2.0, 0.2, 3.0)),
    ("deepseek-reasoner", ("CNY", 4.0, 1.0, 16.0)),
    ("qwen-vl-max", ("CNY", 3.0, 1.5, 9.0)),
    ("qwen-vl-plus", ("CNY", 1.5, 0.75, 4.5)),
    ("qwen2.5-vl", ("CNY", 1.0, 0.5, 2.0)),
    ("glm-4v-flash", ("CNY", 0.0, 0.0, 0.0)),
    ("glm-4v", ("CNY", 4.0, 2.0, 4.0)),
    ("gemini-2.5-flash", ("USD", 0.15, 0.0375, 0.60)),
    ("gemini-2.0-flash", ("USD", 0.10, 0.025, 0.40)),
    ("gpt-4o-mini", ("USD", 0.15, 0.075, 0.60)),
    ("gpt-4o", ("USD", 2.50, 1.25, 10.0)),
]


def resolve_model_pricing(cfg: AIConfig) -> Tuple[str, float, float, float, bool]:
    """Return (currency, input_per_1m, cached_per_1m, output_per_1m, is_custom)."""
    model_l = (cfg.model or "").lower()
    currency, inp, cached, outp = "CNY", 2.0, 0.5, 4.0
    for prefix, preset in MODEL_PRICE_PRESETS:
        if prefix in model_l:
            currency, inp, cached, outp = preset
            break
    is_custom = False
    if cfg.price_currency:
        currency = cfg.price_currency.upper()
    if cfg.input_price_per_1m is not None:
        inp = float(cfg.input_price_per_1m)
        is_custom = True
    if cfg.cached_input_price_per_1m is not None:
        cached = float(cfg.cached_input_price_per_1m)
        is_custom = True
    elif cfg.input_price_per_1m is not None:
        cached = inp
    if cfg.output_price_per_1m is not None:
        outp = float(cfg.output_price_per_1m)
        is_custom = True
    return currency, inp, cached, outp, is_custom


def currency_symbol(code: str) -> str:
    return "¥" if code.upper() in ("CNY", "RMB") else ("$" if code.upper() == "USD" else f"{code} ")


@dataclass
class UsageStats:
    calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0


class UsageTracker:
    """Tracks per-session and persistent JSONL token usage & estimated costs."""

    def __init__(self, cfg: AIConfig, log_path: Path) -> None:
        self.cfg = cfg
        self.log_path = log_path
        self.currency, self.in_price, self.cache_price, self.out_price, self.is_custom = resolve_model_pricing(cfg)
        self.session = UsageStats()
        self.by_tag: Dict[str, UsageStats] = defaultdict(UsageStats)
        self.prior_history_cost: float = self._load_prior_history_cost()

    def _load_prior_history_cost(self) -> float:
        if not self.log_path.is_file():
            return 0.0
        total = 0.0
        try:
            with self.log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        total += float(rec.get("estimated_cost", 0.0) or 0.0)
                    except Exception:
                        continue
        except Exception:
            return 0.0
        return total

    @property
    def cumulative_cost(self) -> float:
        return self.prior_history_cost + self.session.estimated_cost

    def budget_exceeded(self) -> bool:
        cap = float(getattr(self.cfg, "max_budget", 0.0) or 0.0)
        return cap > 0 and self.cumulative_cost >= cap

    def _extract_tokens(self, usage_obj: Any) -> Tuple[int, int, int, int]:
        if usage_obj is None:
            return 0, 0, 0, 0
        prompt_t = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        comp_t = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        total_t = int(getattr(usage_obj, "total_tokens", 0) or (prompt_t + comp_t))
        # Check DeepSeek `prompt_cache_hit_tokens` or OpenAI `prompt_tokens_details.cached_tokens`
        cached_t = int(getattr(usage_obj, "prompt_cache_hit_tokens", 0) or 0)
        if cached_t == 0:
            details = getattr(usage_obj, "prompt_tokens_details", None)
            if details is not None:
                if isinstance(details, dict):
                    cached_t = int(details.get("cached_tokens", 0) or 0)
                else:
                    cached_t = int(getattr(details, "cached_tokens", 0) or 0)
        cached_t = min(cached_t, prompt_t)
        return prompt_t, cached_t, comp_t, total_t

    def estimate_cost(self, prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
        uncached = max(0, prompt_tokens - cached_tokens)
        return (
            uncached * self.in_price
            + cached_tokens * self.cache_price
            + completion_tokens * self.out_price
        ) / 1_000_000.0

    def record(self, tag: str, usage_obj: Any, latency_s: float = 0.0) -> Tuple[int, int, int, float]:
        prompt_t, cached_t, comp_t, total_t = self._extract_tokens(usage_obj)
        cost = self.estimate_cost(prompt_t, cached_t, comp_t)

        for bucket in (self.session, self.by_tag[tag]):
            bucket.calls += 1
            bucket.prompt_tokens += prompt_t
            bucket.cached_tokens += cached_t
            bucket.completion_tokens += comp_t
            bucket.total_tokens += total_t
            bucket.estimated_cost += cost

        sym = currency_symbol(self.currency)
        log.info(
            "[Token:%s] 本次: in=%d(cache=%d) out=%d total=%d (%.2fs, 预估 %s%.5f) | "
            "累计(%d次): in=%d out=%d total=%d (预估 %s%.4f)",
            tag, prompt_t, cached_t, comp_t, total_t, latency_s, sym, cost,
            self.session.calls, self.session.prompt_tokens, self.session.completion_tokens,
            self.session.total_tokens, sym, self.session.estimated_cost,
        )

        # Persist to JSONL
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "model": self.cfg.model,
                "tag": tag,
                "prompt_tokens": prompt_t,
                "cached_tokens": cached_t,
                "completion_tokens": comp_t,
                "total_tokens": total_t,
                "estimated_cost": round(cost, 6),
                "currency": self.currency,
                "latency_s": round(latency_s, 2),
            }
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            log.debug("写入 usage_history.jsonl 失败: %s", e)

        return prompt_t, comp_t, total_t, cost

    def format_session_summary(self) -> str:
        sym = currency_symbol(self.currency)
        s = self.session
        rate_note = "自定义单价" if self.is_custom else "参考预设单价，可在config.json自定义"
        lines = [
            "================ AI Token 与费用统计 (本次运行) ================",
            f"  模型: {self.cfg.model} | 单价(/1M): 输入={sym}{self.in_price:g} 缓存={sym}{self.cache_price:g} 输出={sym}{self.out_price:g} ({rate_note})",
            f"  调用次数: {s.calls} 次",
            f"  Token 消耗: 输入={s.prompt_tokens:,} (命中缓存={s.cached_tokens:,}) | 输出={s.completion_tokens:,} | 总计={s.total_tokens:,}",
            f"  预估费用: {sym}{s.estimated_cost:.5f}",
        ]
        if self.by_tag:
            parts = [
                f"{k}={v.calls}次/{v.total_tokens:,}tok/{sym}{v.estimated_cost:.5f}"
                for k, v in sorted(self.by_tag.items())
            ]
            lines.append("  分类明细: " + " | ".join(parts))
        lines.append("===============================================================")
        return "\n".join(lines)

    @staticmethod
    def format_history_summary(log_path: Path) -> str:
        if not log_path.is_file():
            return f"暂无历史调用记录（文件不存在: {log_path}）。"
        totals: Dict[str, UsageStats] = defaultdict(UsageStats)
        currencies: Dict[str, str] = {}
        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                model = str(rec.get("model", "unknown"))
                currencies[model] = str(rec.get("currency", "CNY"))
                st = totals[model]
                st.calls += 1
                st.prompt_tokens += int(rec.get("prompt_tokens", 0))
                st.cached_tokens += int(rec.get("cached_tokens", 0))
                st.completion_tokens += int(rec.get("completion_tokens", 0))
                st.total_tokens += int(rec.get("total_tokens", 0))
                st.estimated_cost += float(rec.get("estimated_cost", 0.0))

        lines = [f"================ 历史累计 AI 消耗 ({log_path.name}) ================"]
        for model, st in sorted(totals.items()):
            sym = currency_symbol(currencies.get(model, "CNY"))
            lines.append(
                f"  [{model}] {st.calls}次 | 输入={st.prompt_tokens:,}(缓存={st.cached_tokens:,}) "
                f"输出={st.completion_tokens:,} 总计={st.total_tokens:,} | 预估={sym}{st.estimated_cost:.5f}"
            )
        lines.append("==================================================================")
        return "\n".join(lines)


def draw_coordinate_grid(screen_1080p: np.ndarray) -> np.ndarray:
    """Overlay a 0..1000 normalized coordinate grid (resolution-independent for all VLMs)."""
    vis = screen_1080p.copy()
    h, w = vis.shape[:2]
    # Vertical & horizontal lines every 100 normalized units (0..1000)
    for n in range(100, 1000, 100):
        x = int(round(w * n / 1000.0))
        y = int(round(h * n / 1000.0))
        cv2.line(vis, (x, 0), (x, h), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, str(n), (x + 4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, str(n), (x + 4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(vis, (0, y), (w, y), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, str(n), (8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, str(n), (8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)
    return vis


def norm_to_1080p(nx: Any, ny: Any) -> Tuple[int, int]:
    """Convert 0..1000 normalized coordinates to canonical 1920x1080 pixels."""
    fx = max(0.0, min(1000.0, float(nx or 0)))
    fy = max(0.0, min(1000.0, float(ny or 0)))
    return int(round(fx * 1920.0 / 1000.0)), int(round(fy * 1080.0 / 1000.0))


def convert_action_coords_to_1080p(parsed: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Normalize AI output: convert (nx, ny, nx2, ny2) in 0..1000 into canonical 1920x1080 (x, y, x2, y2)."""
    if not parsed:
        return parsed
    out = dict(parsed)
    if "nx" in out and "ny" in out:
        x, y = norm_to_1080p(out["nx"], out["ny"])
        out["x"], out["y"] = x, y
    elif "x" in out and "y" in out:
        # Backward safety: if model still emitted 0..1000 in x/y when instructed 0..1000
        vx, vy = float(out["x"] or 0), float(out["y"] or 0)
        if vx <= 1000 and vy <= 1000:
            out["x"], out["y"] = norm_to_1080p(vx, vy)
    if "nx2" in out and "ny2" in out:
        x2, y2 = norm_to_1080p(out["nx2"], out["ny2"])
        out["x2"], out["y2"] = x2, y2
    elif "x2" in out and "y2" in out:
        vx2, vy2 = float(out["x2"] or 0), float(out["y2"] or 0)
        if vx2 <= 1000 and vy2 <= 1000 and (vx2 > 0 or vy2 > 0):
            out["x2"], out["y2"] = norm_to_1080p(vx2, vy2)
    return out


def encode_image_b64(screen_1080p: np.ndarray, add_grid: bool = True, max_w: int = 1280) -> str:
    img = draw_coordinate_grid(screen_1080p) if add_grid else screen_1080p
    h, w = img.shape[:2]
    if w > max_w:
        scale = max_w / w
        img = cv2.resize(img, (max_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    if not ok:
        raise RuntimeError("JPEG 编码截图失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON object from raw LLM output (supports markdown code fences)."""
    if not text:
        return None
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start:end + 1]
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        log.warning("无法解析 AI 返回的 JSON: %s", text[:300])
        return None


class FGOAIAgent:
    """OpenAI-compatible VLM agent for Interlude farming edge cases."""

    def __init__(self, cfg: AIConfig) -> None:
        self.cfg = cfg
        self._client: Optional[OpenAI] = None
        self._call_timestamps: Deque[float] = deque()
        self.debug_dir = APP_DIR / "debug_logs"
        self.usage_log_path = self.debug_dir / "usage_history.jsonl"
        self.tracker = UsageTracker(cfg, self.usage_log_path)
        if cfg.save_debug_images:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

        if cfg.is_ready:
            self._client = OpenAI(
                api_key=cfg.resolved_api_key(),
                base_url=cfg.base_url,
                timeout=cfg.timeout,
            )
            sym = currency_symbol(self.tracker.currency)
            log.info(
                "AI Agent 已启用: model=%s base_url=%s | 计费参考(/1M): in=%s%g cache=%s%g out=%s%g",
                cfg.model, cfg.base_url,
                sym, self.tracker.in_price, sym, self.tracker.cache_price, sym, self.tracker.out_price,
            )
        else:
            log.info("AI Agent 未配置 API Key 或已禁用，将以纯自适应规则模式运行。")

    def format_usage_summary(self) -> str:
        return self.tracker.format_session_summary()

    @property
    def is_ready(self) -> bool:
        return self._client is not None

    def _allow_call(self) -> bool:
        if self.tracker.budget_exceeded():
            sym = currency_symbol(self.tracker.currency)
            log.error(
                "⛔ 已达到预算上限 %s%.2f（累计预估已用 %s%.4f），暂停所有 AI 调用！",
                sym, self.cfg.max_budget, sym, self.tracker.cumulative_cost,
            )
            return False
        now = time.time()
        while self._call_timestamps and now - self._call_timestamps[0] > 3600:
            self._call_timestamps.popleft()
        if len(self._call_timestamps) >= self.cfg.max_calls_per_hour:
            log.warning("已达到每小时 AI 调用上限 (%d)，跳过本次调用。", self.cfg.max_calls_per_hour)
            return False
        self._call_timestamps.append(now)
        return True

    def _save_debug(self, tag: str, screen: np.ndarray, response: Optional[dict]) -> None:
        if not self.cfg.save_debug_images:
            return
        ts = time.strftime("%Y%m%d_%H%M%S")
        img_path = self.debug_dir / f"{ts}_{tag}.jpg"
        try:
            vis = draw_coordinate_grid(screen)
            if response and response.get("action") == "click":
                x, y = int(response.get("x", 0)), int(response.get("y", 0))
                cv2.circle(vis, (x, y), 18, (0, 0, 255), 4)
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                img_path.write_bytes(buf.tobytes())
            if response is not None:
                (self.debug_dir / f"{ts}_{tag}.json").write_text(
                    json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        except Exception as e:
            log.debug("保存调试图失败: %s", e)

    def _ask_vlm(self, system_prompt: str, user_prompt: str, screen: np.ndarray, tag: str, add_grid: bool = True) -> Optional[Dict[str, Any]]:
        if not self.is_ready or not self._allow_call():
            return None
        assert self._client is not None
        b64 = encode_image_b64(screen, add_grid=add_grid)
        t0 = time.time()
        try:
            resp = self._client.chat.completions.create(
                model=self.cfg.model,
                temperature=0.1,
                max_tokens=2048,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                        ],
                    },
                ],
            )
            latency = time.time() - t0
            self.tracker.record(tag, getattr(resp, "usage", None), latency_s=latency)
            content = resp.choices[0].message.content or ""
            parsed = extract_json(content)
            if add_grid:
                parsed = convert_action_coords_to_1080p(parsed)
            log.info("[AI:%s] -> %s", tag, parsed)
            self._save_debug(tag, screen, parsed)
            return parsed
        except Exception as e:
            log.error("AI 调用失败 (%s): %s", tag, e)
            return None

    # ------------------------------------------------------------------
    # 1. Unknown popup / Story / Interlude List Navigator
    # ------------------------------------------------------------------
    def resolve_unknown_or_menu(self, screen: np.ndarray, context_hint: str) -> Optional[Dict[str, Any]]:
        system_prompt = (
            "你是 FGO (Fate/Grand Order) 国服自动化助手的视觉决策模块。"
            "画面上叠有 0~1000 归一化比例坐标网格（左上角 0,0，正中心 500,500，右下角 1000,1000）。\n"
            "你的目标：帮玩家持续自动推进并连刷『幕间物语』，跳过剧情、关闭奖励/技能强化/宝具强化/解锁弹窗、"
            "选择未通关且可点击的幕间物语关卡进入，或在列表已无可见关卡时向下滑动列表。\n"
            "严格只输出一个 JSON 对象，坐标一律使用 0~1000 归一化比例坐标：\n"
            '{"action": "click"|"swipe"|"wait"|"done", "nx": 0~1000整数, "ny": 0~1000整数, "nx2": 整数, "ny2": 整数, "reason": "简短中文原因"}\n'
            "规则：\n"
            "- 如果画面上所有幕间物语都已通关(CLEAR/已通关)或全部灰色未解锁且滚动条已到底，返回 action='done'。\n"
            "- 如果有剧情对话或过场动画，点击右上角跳过或画面中央推进。\n"
            "- 如果有奖励/强化成功/关闭弹窗，点击关闭/确定/下一步。\n"
            "- 如果是助战列表(含锁定的NPC助战)，点击第一个可用的助战条目。\n"
            "- 不要点击消耗圣晶石复活或抽卡按钮！"
        )
        user_prompt = f"当前场景上下文：{context_hint}。请判断当前界面并给出下一步最安全的操作 JSON。"
        return self._ask_vlm(system_prompt, user_prompt, screen, tag="nav", add_grid=True)

    # ------------------------------------------------------------------
    # 2. Formation Restriction (编制限制) Resolver — Discrete Actions + 0..1000 Coords
    # ------------------------------------------------------------------
    def resolve_formation_restriction(
        self, screen: np.ndarray, step_history: List[str]
    ) -> Optional[Dict[str, Any]]:
        system_prompt = (
            "你是 FGO 编队界面视觉专家。当前玩家在刷幕间物语时遇到了『编制限制 / 编成条件 / 先发成员不足』，导致无法直接出击。\n"
            "画面叠有 0~1000 归一化坐标网格（左上 0,0，右下 1000,1000）。\n"
            "为了避免点歪，请**优先使用以下预定义精确动作**（只有选从者列表里的具体头像时才用 click + nx/ny）：\n"
            "- action='close_popup'   : 点击单按钮蓝色提示框底部的白色『关闭』按钮\n"
            "- action='confirm_popup' : 点击双按钮蓝色提示框右下方的白色『确定』/『进行自动编成』按钮\n"
            "- action='cancel_popup'  : 点击双按钮蓝色提示框左下方的白色『取消』/『不进行自动编成』按钮\n"
            "- action='click_slot_1' ~ 'click_slot_6' : 精确点击队伍 1~6 号位卡槽（前排为 1/2/3，后排为 4/5/6）\n"
            "- action='auto_form'     : 点击底部『队伍编成』(自动编成) 按钮一键补齐空缺前排！\n"
            "- action='decide'        : 点击右下角蓝色『决定』按钮（从者选择页或队伍编制页确认）\n"
            "- action='start'         : 已回到队伍确认界面且前排3人已满、限制已满足 -> 点击右下角『开始任务』\n"
            "- action='click'         : 仅用于在从者列表/特殊按钮精确点击，配合 nx(0~1000), ny(0~1000)\n"
            "- action='swipe'         : 滑动列表，配合 nx, ny, nx2, ny2 (0~1000)\n"
            "- action='give_up'       : 仓库确实无满足条件从者时放弃\n\n"
            "最优操作套路：\n"
            "1. 若弹出蓝色单按钮『编制限制』框 -> 返回 close_popup。\n"
            "2. 若弹出蓝色双按钮『先发成员不足，是否前去完成队伍编制？』-> 返回 confirm_popup。\n"
            "3. 若弹出『自动编成确认』弹窗 -> 如果目标限制从者已在前排、只是缺普通队友，返回 confirm_popup 直接自动填满最快！\n"
            "4. 在『队伍编制』界面：如果限制从者（带黄色『编队限制』标）已经在前排 1/2/3 号位，只是还有空位『选择』："
            "直接点击空位（如 click_slot_2），进入从者列表后用 click 选一个高星/高等级可用从者，再返回 decide 完成编队！\n"
            "5. 在『队伍编制』界面，如果前排 1/2/3 号位都已经有人且满足限制，底部是『决定』按钮 -> 返回 decide；如果底部是『开始任务』-> 返回 start。\n"
            "严格只输出一个 JSON 对象：\n"
            '{"action": "...", "nx": 0, "ny": 0, "nx2": 0, "ny2": 0, "reason": "简短中文说明"}'
        )
        hist_text = "\n".join(step_history[-8:]) if step_history else "无"
        user_prompt = f"已执行的调整步骤：\n{hist_text}\n请根据当前截图给出下一步最精确的动作 JSON。"
        return self._ask_vlm(system_prompt, user_prompt, screen, tag="formation", add_grid=True)

    # ------------------------------------------------------------------
    # 3. Hard-Battle Tactical Brain
    # ------------------------------------------------------------------
    def decide_battle_turn(
        self,
        screen: np.ndarray,
        state: BattleState,
        cards: Optional[List[CardInfo]] = None,
    ) -> Optional[Dict[str, Any]]:
        system_prompt = (
            "你是 FGO 战斗战术 AI。当前处于幕间物语战斗中（可能存在锁 NPC 助战、Boss 高血量、回避/无敌/蓄力满格等情况）。\n"
            "请结合截图和结构化状态，决定本回合的战术动作。\n"
            "严格只输出一个 JSON 对象：\n"
            "{\n"
            '  "target_enemy": 1或2或3或null (从左到右1~3号敌方目标，null表示不切换),\n'
            '  "skills": [[技能编号1~9, 己方目标1~3或null], ...], (只选 ready_skills 里的技能)\n'
            '  "use_np_slots": [1, 2, ...], (本回合要释放宝具的己方位置1~3，留空[]表示本回合保留宝具)\n'
            '  "prefer_color": "B"|"A"|"Q"|"AUTO",\n'
            '  "reason": "简短中文战术说明"\n'
            "}\n"
            "注意：\n"
            "- 如果敌方存在无敌/回避且我方无贯通，可选择保留宝具。\n"
            "- 优先集火残血或即将满气槽放宝具的敌人。\n"
            "- 只从 ready_skills_1_to_9 中选择技能，不要瞎编未就绪技能。"
        )
        payload: Dict[str, Any] = {"battle_state": state.summary_dict()}
        if cards:
            payload["cards"] = [
                {
                    "idx": c.index + 1,
                    "color": c.color,
                    "adv": "weak" if c.advantage > 0 else ("resist" if c.advantage < 0 else "normal"),
                    "star": c.crit_star,
                    "sealed": c.sealed,
                }
                for c in cards
            ]
        user_prompt = f"当前战场结构化状态：\n{json.dumps(payload, ensure_ascii=False)}\n请输出本回合战术 JSON。"
        return self._ask_vlm(system_prompt, user_prompt, screen, tag="battle", add_grid=False)
