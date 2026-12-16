Fallback Servants Folder (`fallback_servants/`)
================================================

When an FGO Interlude shows a Formation Restriction (`编制限制`) popup and requires
building a new team from scratch, `ai_interlude` will:

1. Automatically close the `编制限制` popup and place the required restricted servant first
   (matching the popup portrait / bright selectable card, or selecting from Support if unowned).
2. Fill up to 4 remaining empty team slots (`fallback_team_count`, frontline first) using
   servant portrait image matching (0 Token, fast OpenCV matching).

How to choose your 4 servants (you can use either or both):
-----------------------------------------------------------
Option A — Drop servant portrait images directly into this folder:
  - Put up to 4 (or more, in priority order) `.png` / `.jpg` / `.jpeg` / `.webp` / `.bmp`
    portrait images here (e.g. `1_olga.png`, `2_oberon.png`, `3_koyan.png`, `4_castoria.png`).
  - You can copy icons straight from `../../assets/servantface/` or crop servant portraits
    from screenshots.
  - To provide multiple ascension portraits for the SAME servant, put them inside a subfolder
    (e.g. `fallback_servants/1_morgan/a.png`, `fallback_servants/1_morgan/b.png`).

Option B — List servant names in `../config.json` under `gameplay.fallback_team_servants`:
  - Example:
    "fallback_team_servants": [
        "U－奥尔加玛丽",
        "奥伯龙",
        "光之高扬斯卡娅",
        "阿尔托莉雅·Caster"
    ]
  - Supports official BBChannel names as well as common aliases (e.g. "C呆", "杀狐", "梅林", "玛修")
    from `servant_info_CH.json`, automatically loading ALL ascension portraits from `assets/servantface/`.

Note:
  - If both this folder and `fallback_team_servants` are empty, the builder automatically
    seeds from your BBChannel `scripts_settings.json` frontline servants and fills any
    remaining slots with the highest-level selectable servants at the top of the roster.
  - You can toggle this feature on/off live via the `自建队: 开/关` button in the floating
    BBChannel overlay, or via `gameplay.auto_build_restricted_team` in `config.json`.
