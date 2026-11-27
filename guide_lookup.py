"""FGO Mooncell (fgo.wiki) Interlude & High-Difficulty Walkthrough Fetcher.

When a battle fails once on a gimmick/high-difficulty Interlude, this module fetches
the exact structured enemy/Break-Bar/gimmick data from Mooncell's public MediaWiki API
(`<从者名>/从者任务`), caches it locally in `debug_logs/guide_cache.json`, and extracts
the matching quest section so the Tactical VLM can play around boss mechanics cleanly.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import requests

from config import APP_DIR

log = logging.getLogger("fgo_ai.guide")

DEFAULT_WIKI_API = "https://fgo.wiki/api.php"
CACHE_PATH = APP_DIR / "debug_logs" / "guide_cache.json"
USER_AGENT = "BBChannel-AI-Copilot/1.0 (https://github.com/auwc/BBChannel-AI-Copilot)"


def clean_wikitext(raw: str) -> str:
    """Convert Mooncell MediaWiki markup into compact, LLM-friendly Chinese plain text."""
    if not raw:
        return ""
    s = raw
    # Remove HTML comments and category tags
    s = re.sub(r"<!--.*?-->", "", s, flags=re.DOTALL)
    s = re.sub(r"\[\[分类:[^\]]+\]\]", "", s)
    # Replace <br> / <br/> with newline or separator
    s = re.sub(r"<br\s*/?>", " / ", s, flags=re.IGNORECASE)
    # Strip bold/italic quotes
    s = s.replace("'''", "").replace("''", "")
    # Simplify {{heimu|text}} -> text, {{道具|name}} -> name, {{特性|x}} -> [特性:x]
    s = re.sub(r"\{\{heimu\|([^}]+)\}\}", r"\1", s)
    s = re.sub(r"\{\{道具\|([^}|]+)(?:\|[^}]*)?\}\}", r"\1", s)
    s = re.sub(r"\{\{特性\|([^}|]+)(?:\|[^}]*)?\}\}", r"[\1]", s)
    # Simplify {{敌人1|名称|别名|职阶|等级|血量...}} -> 名称(别名, 职阶 Lv.等级 HP:血量)
    def _fmt_enemy(m: re.Match) -> str:
        parts = [p.strip() for p in m.group(1).split("|")]
        name = parts[0] if len(parts) > 0 else ""
        alias = parts[1] if len(parts) > 1 and parts[1] else ""
        cls = parts[2] if len(parts) > 2 else ""
        lv = parts[3] if len(parts) > 3 else ""
        hp = parts[4] if len(parts) > 4 else ""
        extra = " ".join(p for p in parts[5:] if p)
        label = f"{name}({alias})" if alias else name
        out = f"{label} [{cls} Lv.{lv} HP:{hp}]"
        if extra:
            out += f" {extra}"
        return out

    s = re.sub(r"\{\{敌人\d*\|([^}]+)\}\}", _fmt_enemy, s)
    # Simplify [[target|label]] -> label, [[target]] -> target
    s = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    # Strip leftover HTML tags
    s = re.sub(r"<[^>]+>", "", s)
    # Collapse noisy whitespace
    lines = [ln.strip() for ln in s.splitlines()]
    kept: List[str] = []
    skip_prefixes = ("|图标=", "|标题背景颜色=", "|牵绊=", "|经验=", "|QP=", "|战利品=", "|一战利品=", "|二战利品=", "|三战利品=", "|四战利品=")
    for ln in lines:
        if not ln:
            continue
        if any(ln.startswith(p) for p in skip_prefixes):
            continue
        kept.append(ln)
    return "\n".join(kept)


def extract_matching_quest_section(wikitext: str, quest_title: str = "", max_chars: int = 2400) -> str:
    """Extract the most relevant Interlude/Rank-Up section from a servant's `从者任务` page."""
    cleaned = clean_wikitext(wikitext)
    if not cleaned:
        return ""

    # Split into level-2/level-3 wiki sections (===幕间物语1===, ===强化任务1===, etc.)
    sections = re.split(r"(?m)(?=^===+[^=]+===+\s*$)", cleaned)
    if len(sections) <= 1:
        return cleaned[:max_chars]

    def _norm_with_num(text: str) -> str:
        t = (text or "").strip().lower()
        for src, dst in (("ⅳ", "4"), ("ⅲ", "3"), ("ⅱ", "2"), ("ⅰ", "1"), ("iv", "4"), ("iii", "3"), ("ii", "2")):
            t = t.replace(src, dst)
        return re.sub(r"[\s·・，。！？!?,.:：\-]+", "", t)

    q_exact = _norm_with_num(quest_title)
    if q_exact:
        # Pass 1: exact normalized match preserving Interlude part numerals (Ⅰ/Ⅱ/Ⅲ/II/2)
        for sec in sections:
            if q_exact in _norm_with_num(sec):
                return sec[:max_chars]

    q_norm = re.sub(r"[\s·・，。！？!?,.:：\-ⅠⅡⅢⅣiv1234]+", "", (quest_title or "")).lower()
    if q_norm:
        best_sec = ""
        best_score = 0
        for sec in sections:
            sec_norm = re.sub(r"[\s·・，。！？!?,.:：\-]+", "", sec).lower()
            if q_norm in sec_norm:
                return sec[:max_chars]
            overlap = sum(1 for ch in set(q_norm) if ch in sec_norm)
            if overlap > best_score:
                best_score = overlap
                best_sec = sec
        if best_sec and best_score >= max(3, len(set(q_norm)) // 2):
            return best_sec[:max_chars]

    # Prefer Interlude sections if quest_title wasn't matched
    interlude_secs = [s for s in sections if "幕间" in s[:40]]
    if interlude_secs:
        return "\n\n".join(interlude_secs)[:max_chars]
    return cleaned[:max_chars]


class MooncellGuideClient:
    """Fetches & caches FGO Interlude walkthroughs from Mooncell (`fgo.wiki`)."""

    def __init__(self, wiki_api: str = DEFAULT_WIKI_API, cache_path: Path = CACHE_PATH, timeout: float = 10.0) -> None:
        self.wiki_api = (wiki_api or DEFAULT_WIKI_API).strip()
        self.cache_path = Path(cache_path)
        self.timeout = timeout
        self._cache: Dict[str, str] = self._load_cache()

    def _load_cache(self) -> Dict[str, str]:
        if not self.cache_path.is_file():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _get_json(self, params: dict) -> dict:
        resp = requests.get(
            self.wiki_api,
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def resolve_servant_quest_page_title(self, servant_name: str) -> Optional[str]:
        """Resolve a servant name (even partial/alias) to Mooncell's `<从者名>/从者任务` page title."""
        name = (servant_name or "").strip()
        if not name:
            return None
        try:
            data = self._get_json(
                {"action": "opensearch", "search": name, "limit": 8, "format": "json"}
            )
            titles = data[1] if isinstance(data, list) and len(data) > 1 and isinstance(data[1], list) else []
            for t in titles:
                if t.endswith("/从者任务"):
                    return t
            if titles:
                return f"{titles[0]}/从者任务"
        except Exception as e:
            log.debug("Mooncell opensearch 失败 (%s): %s", name, e)
        return f"{name}/从者任务"

    def fetch_page_wikitext(self, page_title: str) -> str:
        """Fetch raw wikitext of a Mooncell page via MediaWiki query revisions API."""
        try:
            data = self._get_json(
                {
                    "action": "query",
                    "titles": page_title,
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "redirects": 1,
                    "format": "json",
                }
            )
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                if "missing" in page:
                    continue
                revs = page.get("revisions") or []
                if revs:
                    return str(revs[0].get("slots", {}).get("main", {}).get("*", "") or "")
        except Exception as e:
            log.warning("拉取 Mooncell 页面 [%s] 失败: %s", page_title, e)
        return ""

    def lookup_interlude_guide(self, servant_name: str = "", quest_title: str = "") -> str:
        """Return cleaned Mooncell quest gimmick/enemy data for the given servant & quest title.

        Uses local disk cache first; returns empty string gracefully if offline or not found.
        """
        cache_key = f"{(servant_name or '').strip()}|{(quest_title or '').strip()}"
        if cache_key in self._cache and self._cache[cache_key]:
            log.info("📚 命中本地 Mooncell 攻略缓存: %s", cache_key)
            return self._cache[cache_key]

        candidates: List[str] = []
        if servant_name:
            resolved = self.resolve_servant_quest_page_title(servant_name)
            if resolved:
                candidates.append(resolved)
            raw_title = f"{servant_name.strip()}/从者任务"
            if raw_title not in candidates:
                candidates.append(raw_title)

        for page_title in candidates:
            raw = self.fetch_page_wikitext(page_title)
            if raw:
                section = extract_matching_quest_section(raw, quest_title=quest_title)
                if section:
                    log.info("📚 成功从 Mooncell 拉取攻略 [%s] (%d 字符)", page_title, len(section))
                    self._cache[cache_key] = section
                    self._save_cache()
                    return section

        log.info("未在 Mooncell 匹配到 [%s] 的从者任务页，将由 AI 结合战斗截图直接分析高难机制。", cache_key)
        return ""
