# R.O.S.H. Assistant — Project Rules & Data Baseline

## Dota 2 Patch Baseline (Strict)

- **Current Target Patch: Dota 2 `7.42a`** (mirrored in `src/config.rs::TARGET_DOTA_PATCH`).
- **No legacy map or gameplay data is permitted.** Never hardcode, import, or fall back to map layouts, neutral camp coordinates, camp rosters, creep spawn points, flooded camp rules, tower coordinates, or minimap bounds from any patch older than `7.42a` (including `7.33`, `7.38`, `7.40`, or `7.41`).
- **Data Provenance Policy:**
  - All map geometry (neutral camp spawners & spawn boxes, flooded/evolving camp tags, lane creep `path_corner` splines, towers, Twin Gates, Lotus Pools, Wisdom Shrines, Rune spots, and minimap overview bounds) and neutral creep reward/scaling tables MUST be sourced directly from **`7.42a`** game files (e.g. static read-only extraction from the local installed `7.42a` Dota 2 `maps/dota.vpk` / `pak01_dir.vpk`) or verified official `7.42a` Valve data.
  - Every static/generated map, camp, or creep data file MUST include `"patch": "7.42a"` and be validated against `config::TARGET_DOTA_PATCH` at load time, rejecting mismatched or missing versions.
- **Required `7.42a` Invariants for Farming Route Planning:**
  - **Home Jungle System (`7.42`):** Non-amphibian, non-ancient neutral camps are strictly side-specific (Radiant vs. Dire have distinct camp pools, including Radiant Radigull / Eimermole and Dire Odobenus; legacy Medium Centaur, Large Warpine Raider, and neutral Ancient Thunderhide camps were removed).
  - **Flooded / Amphibian Camps (`7.41+`):** River/stream flooded camps evolve over game time with camp-specific caps (some cap at Large, bounty-adjacent camps can evolve up to Ancient); former stream-end Ancients were demoted/relocated.
  - **Neutral Bounty Scaling (`7.42`):** Neutral gold bounty scales by alternating `+1 min` and `+1 max` per upgrade cycle (not flat `+1` to both); XP scaling is `+4` per cycle.
  - **Lane Creep Waves (`7.40`–`7.42a`):** Radiant mid lane creep spawn is aligned forward in front of Radiant Tier 3 (matching Dire); Safelane T1 tower & pull-camp geometry reflects `7.41`–`7.42a` adjustments; melee & flagbearer gold bounties scale every `7:30` (flagbearer AoE radius `1500`).

## Architecture Boundaries

- Read-only external assistant only: **never** inject into the Dota 2 process, **never** read game memory, and **never** automate player inputs.
- Only use official Valve GSI, static read-only VPK/file parsing, screen region capture (`WDA_EXCLUDEFROMCAPTURE` for overlays), and visual HUD guidance.
