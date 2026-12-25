# R.O.S.H. Assistant — Project Rules, Patch Baseline & Module Router

## Dota 2 Patch Baseline (Strict)

- **Current Target Patch: Dota 2 `7.42a`** (mirrored in `src/config.rs::TARGET_DOTA_PATCH` and `crates/rosh-core/src/types.rs::TARGET_DOTA_PATCH`).
- **No legacy map or gameplay data is permitted.** Never hardcode, import, or fall back to map layouts, neutral camp coordinates, camp rosters, creep spawn points, flooded camp rules, tower coordinates, or minimap bounds from any patch older than `7.42a` (including `7.33`, `7.38`, `7.40`, or `7.41`).
- **Data Provenance Policy:**
  - All map geometry (neutral camp spawners & spawn boxes, flooded/evolving camp tags, lane creep `path_corner` splines, towers, Twin Gates, Lotus Pools, Wisdom Shrines, Rune spots, and minimap overview bounds) and neutral creep reward/scaling tables MUST be sourced directly from **`7.42a`** game files (static read-only extraction from local installed `7.42a` `maps/dota.vpk` / `pak01_dir.vpk`) or verified official `7.42a` Valve data.
  - Every static/generated map, camp, or creep data file MUST include `"patch": "7.42a"` and be validated against `TARGET_DOTA_PATCH` at load time, rejecting mismatched or missing versions.
- **Required `7.42a` Invariants for Farming Route Planning:**
  - **Home Jungle System (`7.42`):** Non-amphibian, non-ancient neutral camps are strictly side-specific (Radiant vs. Dire have distinct camp pools, including Radiant Radigull / Eimermole and Dire Odobenus; legacy Medium Centaur, Large Warpine Raider, and neutral Ancient Thunderhide camps were removed).
  - **Flooded / Amphibian Camps (`7.41+`):** River/stream flooded camps evolve over game time with camp-specific caps (some cap at Large, bounty-adjacent camps can evolve up to Ancient); former stream-end Ancients were demoted/relocated.
  - **Neutral Bounty Scaling (`7.42`):** Neutral gold bounty scales by alternating `+1 min` and `+1 max` per upgrade cycle (not flat `+1` to both); XP scaling is `+4` per cycle.
  - **Lane Creep Waves (`7.40`–`7.42a`):** Radiant mid lane creep spawn is aligned forward in front of Radiant Tier 3 (matching Dire); Safelane T1 tower & pull-camp geometry reflects `7.41`–`7.42a` adjustments; melee & flagbearer gold bounties scale every `7:30` (flagbearer AoE radius `1500`).

## Architecture Boundaries

- Read-only external assistant only: **never** inject into the Dota 2 process, **never** read game memory, and **never** automate player inputs.
- Only use official Valve GSI, static read-only VPK/file parsing, screen region capture (`WDA_EXCLUDEFROMCAPTURE` for overlays), and visual HUD guidance.

## Low-Token 3-Step Workflow & Blast-Radius Protocol (Mandatory)

Follow this 3-step loop on every non-trivial feature or tuning task:
1. **Before editing (Locate & Scope):** Run `python tools/arch_map.py impact <file>` (or `--git-diff`) to see exact downstream blast radius & silent contracts, then check `docs/ARCHITECTURE.md` or run `python tools/arch_map.py outline <file>` and use ranged `read_file(StartLine, EndLine)` — never read whole >1,000-line monoliths.
2. **While editing (Stay Single-Layer & Low-Noise):** Keep edits scoped to one architectural layer per session (if a task spans unrelated domains, propose splitting into separate sessions). Keep production edits out of sibling `*_tests.rs` files unless updating tests; treat `assets/` as active production truth and ignore `tools/farm_model/artifacts/archive/` and `tools/minimap_ml/runs/`.
3. **After editing (Visual Diff + Guard Verification):**
   - For Overlay UI, Decision/Farm, Minimap CV, or Draft changes, run the matching **Visual Lab microscope** (Before vs After → `data/visual_lab/*_diff.html`) and surface the clickable HTML report alongside unit tests / `ci-gate`.
   - Run `python tools/arch_map.py check` after adding modules, editing IPC, or changing contracts (when module structure changes, run `cargo fmt --all` **before** `python tools/arch_map.py generate-doc`, then verify `check --strict-doc`).

## Task-to-Module Routing Table

| Task Area | Primary Entry Files (Read First) | Cross-Boundary Contract | Fast Verification Command |
| :--- | :--- | :--- | :--- |
| **Overlay UI (Direct2D)** | `src/tactical_overlay.rs`, `src/preview_lab.rs` | Consumes `TacticalSnapshotPayload` (0 impact on core/CV) | `cargo test --bin dota2-rosh-assistant tactical_overlay` & `--preview-lab render` |
| **HUD / Calibration WebView** | `assets/hud.html`, `assets/calibration.html`, `src/ipc_handlers.rs` | `IpcKind` (snake_case) & `HudStatePayload` | `python tools/arch_map.py check` & `cargo test --bin dota2-rosh-assistant ipc_handlers` |
| **Draft Solver & Item Builds** | `src/solver.rs`, `src/builds.rs`, `src/meta_snapshot.rs`, `src/draft_lab.rs` | `assets/meta_snapshot_7.42a.json`, `assets/default_pos_rates.json` | `cargo test --bin dota2-rosh-assistant` & `--draft-lab` |
| **Draft Capture / OCR / Grid** | `src/capture.rs`, `src/ocr.rs`, `src/matcher.rs`, `src/grid_scanner.rs` | `AppConfig` ROIs & `%LOCALAPPDATA%` templates | `cargo test --bin dota2-rosh-assistant` |
| **Minimap CV (ONNX / ZNCC)** | `src/minimap_nn.rs`, `src/minimap_tracker.rs` | Outputs `MinimapFrameResult`; ONNX `[1,6,256,256]` / `[1,3,32,32]` | `cargo test --bin dota2-rosh-assistant minimap` & `visual_diff.py` |
| **Fog GBDT & Threat Engine** | `crates/rosh-core/src/contracts.rs`, `fog_model.rs`, `tactical_engine.rs`, `threat_tracker.rs` | 68-dim features ↔ `assets/fog_gbdt_7.42a.json` & `ci-gate` | `cargo test -p rosh-core` & `ci-gate` |
| **Farm Route & Value GBDT** | `crates/rosh-core/src/farm_planner.rs`, `farm_value_model.rs`, `farm_graph.rs` | 58-dim features ↔ `assets/farm_value_pos{1,2}_7.42a.json` + weights | `cargo test -p rosh-core farm` & `ci-gate` |
| **Map / Camp / Lane Foundation** | `crates/rosh-core/src/map_data.rs`, `lane_forecast.rs`, `farm_state.rs`, `src/map_data.rs` | **Highest blast radius:** feeds CV, Fog 68d, Farm 58d, & local cache | `cargo test --workspace --locked` & `ci-gate` |
| **Live Orchestration & Entry** | `src/tactical_runtime.rs`, `src/main.rs`, `src/gsi.rs` | Wires `MinimapTracker` → `DecisionCore::step()` → `TacticalOverlayWindow` | `cargo test --workspace --locked` |
| **Offline Replay Audit / CI Gate** | `tools/replay_audit/src/ci_gate.rs`, `core_replay_eval.rs`, `farm_eval.rs`, `visual_diff.rs` | 10 pinned held-out matches in `benchmarks/splits_7.42a.json` | `ci-gate` & `visual-snapshot` / `visual-diff` |

## 6 Silent Non-Compiler Contracts (Always Check `arch_map.py impact`)

- **Fog 68-dim GBDT** (`fog_model.rs` ↔ `assets/fog_gbdt_7.42a.json` ↔ `tools/fog_model/train_fog_gbdt.py`)
- **Farm 58-dim Value GBDT & Weights** (`farm_value_model.rs` + `farm_planner.rs` ↔ `assets/farm_value_pos{1,2}_7.42a.json` + `assets/farm_planner_weights_7.42a.json`)
- **Minimap ONNX Tensors** (`src/minimap_nn.rs` ↔ `assets/models/*.onnx` ↔ `tools/minimap_ml/*.py`)
- **WebView JSON IPC** (`src/ipc_handlers.rs::IpcKind` ↔ `assets/{hud,calibration}.html`)
- **Local VPK Cache** (`src/vpk.rs` + `src/map_data.rs` → `%LOCALAPPDATA%/.../cache/map_geometry_7.42a.json` → live runtime & all offline tools)
- **Meta Snapshot Cross-Consumers** (`assets/meta_snapshot_7.42a.json` & `assets/default_pos_rates.json` → Draft UI + `fog_model/download_742a_replays.py` + `farm_model/common.py`)

## Visual Lab Before/After Microscopes (No Dota 2 Client Needed)

- **Overlay UI Diff:** `cargo run --bin dota2-rosh-assistant -- --preview-lab render --baseline data/visual_lab/overlay_baseline` → `overlay_diff.html`
- **Decision / Farm Map Diff:** `cargo run --release --locked -p rosh-replay-audit -- visual-snapshot benchmarks/golden_7.42a.json.gz after.json` + `visual-diff before.json after.json decision_diff.html`
- **Minimap CV Diff:** `python tools/minimap_ml/visual_diff.py eval-diff --manifest <manifest.json> --before-det <b.onnx> --after-det <a.onnx> --out minimap_diff.html` (or `self-test --out minimap_diff.html`)
- **Draft & Solver Diff:** `cargo run --bin dota2-rosh-assistant -- --draft-lab snapshot --out before.json --bracket DIVINE` + `diff before.json after.json draft_diff.html`
