# 7.42a Farming Terminal Value Offline Pipeline (`tools/farm_model`)

Stage **C1** offline data cleaning, sample construction, LightGBM training, and evaluation pipeline for Dota 2 **`7.42a`** Pos 1 (Carry) & Pos 2 (Mid) farming route terminal value modeling.

> Strict patch baseline: **`7.42a`** (`game_build >= 7045`). All map geometry, 28 neutral camps (Home Jungle & Flooded evolution), 7.42 neutral bounty scaling (`+0.5g / +4 XP` per `7:30` cycle), 29 tactical zones, and lane creep splines are loaded directly from verified `7.42a` `map_geometry_7.42a.json`. All 10 pinned CI golden held-out matches (`9162386948..9163695501`) are strictly excluded and asserted absent in both extraction and training.

## Modules

| Script | Responsibility |
| :--- | :--- |
| `common.py` | Shared `7.42a` constants, `PINNED_HELDOUT_MATCH_IDS`, 128/128 hero ID mapping (incl. `150=bex`, `155=largo`), `MapGeometry742a`, `FARM_VALUE_FEATURE_NAMES` (58 dims), and exact IEEE-754 `float32`-floor `GbdtTree` flattener/evaluator matching `rosh-core::fog_model::GbdtTree`. |
| `sync_pro_provenance.py` | Syncs verified `7.42a` `/api/proMatches` provenance into `data/replay_audit_v4/match_sources.json`, backfills `game_build >= 7045` in `pro_experts_manifest_7.42a.json`, and strips pinned held-out IDs from the manifest. |
| `extract_farm_dataset.py` | Multi-process `7.42a` replay parser, real creep/neutral gold (`gold_reason in {13, 14}`) + networth attributor (with remote illusion/summon kill stitching), strict Pos 1 vs Pos 2 separator, 6–30 min effective farming window cleaner, per-(role, hero) top-25% 15m/20m economy & low-death filter (`--econ-quantile 0.75 --max-deaths-20m 2 --max-deaths-30m 5`), Tier 1 (`3x`) / Tier 2 (`2x`) / Pool (`1x`) weighting, and `illusion_multi` isolator. |
| `train_farm_value.py` | Match-level stratified Train/Val/Test split (`match_id` disjoint), trains single-body Pos 1 and Pos 2 LightGBM Terminal Value GBDTs (`is_illusion_multi == 0`), computes 5-Fold Match-Level OOF CV + Spatial-55d ablation, asserts `< 0.05g` numerical parity vs flattened `GbdtTree`, and exports `"patch": "7.42a"` JSON artifacts to `tools/farm_model/artifacts/`. |
| `eval_farm_value.py` | Evaluates exported pure-Rust JSON artifacts directly on strictly unseen Test and Pro-only Test splits: MAE, RMSE, R², Pearson r, overall / within-2m-clock / within-trajectory Spearman Rank, baseline comparisons (including `FarmRoutePlanner::end_position_potential`), hero-archetype buckets, and an isolated `illusion_multi` OOD audit. |

## C1 Verified Dataset & Offline Benchmark Summary (`7.42a`, `game_build 7045..7054`)

### Replay Pool Provenance
- **Total verified `7.42a` v4 `.json.gz` replays**: **514** (`0` legacy builds; `0.0 MB` `.dem` retained).
- **Pinned CI held-out matches strictly excluded**: **10** (`9162386948..9163695501`).
- **Non-held-out training/eval pool (504 matches)**:
  - **203 official `7.42a` pro tournament matches**: `27` curated whitelist `pro_experts` (`Pos 1: 9` [watson], `Pos 2: 18` [gpk~: 16, Mikoto: 2]; note `7.42a` `build >= 7045` released ~Dec 19, 2026 at `match_id ~= 9,153,580,000`, exhausting all downloadable whitelist & `proMatches` games in the 6-day window) + `176` `proMatches` tournament matches.
  - **301 high-MMR fallback pool matches** (`300` Divine + `1` Immortal/Pro) strictly filtered by same-hero top-25% 15/20m economy and low deaths.

### Cleaned Effective Farming Windows (`6:00–30:00`, `stride=10s`, 0 deaths in next 60s, non-TF / non-HG)
| Role | Kept Trajs | Unique Matches (Pro / Expert) | Unique Heroes | Total Windows | Single-Body | `illusion_multi` (Isolated) | `y_60s` Mean ± Std (Single) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pos 1 (Carry)** | 144 / 840 | 136 (91 Pro / 7 Expert) | 39 | 12,187 | 12,092 | 95 (`0.78%`) | `514.5 ± 210.6g` |
| **Pos 2 (Mid)** | 143 / 799 | 137 (84 Pro / 11 Expert) | 45 | 9,871 | 9,724 | 147 (`1.49%`) | `414.4 ± 201.0g` |

### Offline Evaluation (Pure-Rust JSON Artifacts on Strictly Unseen Test + 5-Fold Match-OOF CV)
| Role & Evaluation Split | Model / Baseline | MAE (g) | RMSE (g) | R² | Spearman ρ | 2m-Clock ρ | Within-Traj ρ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pos 1 Unseen Test** (`27m, n=2,323`) | Rust Heuristic (`end_position_potential`) | 156.7 | 201.9 | 0.0216 | 0.2143 | 0.1570 | — |
| **Pos 1 Unseen Test** (`27m, n=2,323`) | `Clock + Level + Heuristic` Linear | 149.5 | 194.9 | 0.0889 | 0.3639 | 0.1992 | — |
| **Pos 1 Unseen Test** (`27m, n=2,323`) | **Pos 1 GBDT (185 trees, 131 KB)** | **140.0** | **183.2** | **0.1946** | **0.4653** | **0.3461** | **0.4187** |
| **Pos 1 Unseen Pro-Only** (`18m, n=1,626`) | **Pos 1 GBDT** | **147.2** | **190.9** | **0.1568** | **0.4140** | **0.2591** | **0.3880** |
| **Pos 1 5-Fold Match-OOF CV** (`135m, n=12,092`) | **Pos 1 GBDT** (Pro-Only `n=8,683`) | **141.6** (145.8) | — | **0.2312** (0.2066) | **0.4814** (0.4463) | — | — |
| **Pos 2 Unseen Test** (`27m, n=2,044`) | Rust Heuristic (`end_position_potential`) | 156.7 | 198.4 | 0.0153 | 0.1074 | 0.1278 | — |
| **Pos 2 Unseen Test** (`27m, n=2,044`) | `Clock + Level + Heuristic` Linear | 150.6 | 192.0 | 0.0774 | 0.2577 | 0.1070 | — |
| **Pos 2 Unseen Test** (`27m, n=2,044`) | **Pos 2 GBDT (294 trees, 113 KB)** | **149.8** | **190.2** | **0.0952** | **0.3068** | **0.2194** | **0.2890** |
| **Pos 2 Unseen Pro-Only** (`17m, n=1,388`) | **Pos 2 GBDT** | **151.8** | **193.5** | **0.0956** | **0.3172** | **0.1948** | **0.3110** |
| **Pos 2 5-Fold Match-OOF CV** (`134m, n=9,724`) | **Pos 2 GBDT** (Pro-Only `n=6,702`) | **145.5** (147.4) | — | **0.1331** (0.1171) | **0.3573** (0.3390) | — | — |
| **Isolated `illusion_multi` OOD (Pos 2)** | `Broodmother, Meepo, Arc Warden` (`n=147`) | 232.5 | 327.3 | -0.2833 | 0.5151 | — | bias `-195.6g` |

- Tree export parity vs LightGBM: Pos 1 `max_abs_diff = 0.000154g`, Pos 2 `max_abs_diff = 0.000155g`.

## End-to-End Commands

```powershell
# 1. Sync verified 7.42a proMatches provenance
tools\fog_model\.venv\Scripts\python.exe -u tools\farm_model\sync_pro_provenance.py

# 2. Extract & clean Pos 1 / Pos 2 effective farming windows (6..30 min)
tools\fog_model\.venv\Scripts\python.exe -u tools\farm_model\extract_farm_dataset.py `
  --audit-dir data\replay_audit_v4 `
  --out-dir tools\farm_model\data `
  --stride 10 --econ-quantile 0.75 --max-deaths-20m 2 --max-deaths-30m 5

# 3. Train Pos 1 & Pos 2 LightGBM Terminal Value models (strict match-level split)
tools\fog_model\.venv\Scripts\python.exe -u tools\farm_model\train_farm_value.py `
  --data-dir tools\farm_model\data `
  --out-dir tools\farm_model\artifacts `
  --colsample 0.70 --reg-alpha 4.0

# 4. Evaluate exported JSON artifacts directly on unseen Test & Pro-Only Test
tools\fog_model\.venv\Scripts\python.exe -u tools\farm_model\eval_farm_value.py `
  --data-dir tools\farm_model\data `
  --artifacts-dir tools\farm_model\artifacts
```

## C2 & C3 Handoff Contract

### Produced Artifacts (Ready for Batch 2 Promotion)
- `tools/farm_model/artifacts/farm_value_pos1_7.42a.json` — Pos 1 Carry 58-dim GBDT (`131.1 KB`, `185` trees, `"patch": "7.42a"`).
- `tools/farm_model/artifacts/farm_value_pos2_7.42a.json` — Pos 2 Mid 58-dim GBDT (`112.9 KB`, `294` depth-3 trees, `"patch": "7.42a"`).
- `tools/farm_model/artifacts/split_manifest_7.42a.json` — Locked match-level Train/Val/Test IDs (for C3 LTR reuse without leakage).
- `tools/farm_model/artifacts/eval_report_7.42a.json` — Full offline benchmark metrics & per-hero/archetype breakdowns.
- `tools/farm_model/data/farm_dataset_{pos1,pos2}_7.42a.npz` + `extract_report_7.42a.json` — Cleaned feature/label arrays including `next_zone_idx` (+20s destination), `y_future30_gold`, `y_future60_lane_gold`, `y_future60_neutral_gold`, `sample_weight`, `source_tier`, and `is_illusion_multi`.

### Pure-Rust JSON Schema (`schema_version = 1`, `"patch": "7.42a"`)
```json
{
  "schema_version": 1,
  "patch": "7.42a",
  "model_kind": "farm_terminal_value_gbdt",
  "model_version": "farm-val-pos1-c1-v1-58d",
  "role": "pos1",
  "target": "future_60s_creep_neutral_gold",
  "target_unit": "gold",
  "horizon_secs": 60,
  "clock_window_secs": [360, 1800],
  "illusion_multi_isolated": true,
  "illusion_multi_hero_ids": [12, 61, 82, 89, 109, 113],
  "feature_dim": 58,
  "feature_names": ["clock_norm", "..."],
  "base_score": 0.0,
  "output_clip_range": [0.0, 1400.0],
  "trees": [{ "nodes": [{ "f": 14, "v": 0.6125, "l": 1, "r": 2 }] }]
}
```
- Tree node layout (`f: i16, v: f32, l: u16, r: u16`) is bit-for-bit identical to `crates/rosh-core/src/fog_model.rs::GbdtTree`.
- Load-time validation in C2 MUST assert `model.patch == TARGET_DOTA_PATCH` (`"7.42a"`) and `model.feature_names.len() == 58`.

### C2 Integration Hook (`crates/rosh-core/src/farm_planner.rs`)
1. Copy/promote verified artifacts into `assets/farm_value_pos1_7.42a.json` and `assets/farm_value_pos2_7.42a.json` (Stage C1 kept `assets/` untouched to respect parallel boundaries).
2. Route by `FarmRoleStyle`: `SafeCarry` -> Pos 1, `MidTempo` -> Pos 2, `OfflaneCore` -> keep heuristic `end_position_potential`.
3. Guard `illusion_multi_hero_ids` (`[12, 61, 82, 89, 109, 113]`): keep heuristic `end_position_potential` (or damp ML weight) because single-body value models systematically underestimate multi-lane illusion/clone gold (`-195.6g` bias on Pos 2).
4. In `solve_short_horizon_route()`, compute the 58-dim feature vector at each candidate route endpoint `(end_pos, end_clock, end_zone)` (masking `used_camps_this_min` as cleared, using `danger_of(end_zone)` for `local_enemy_pressure`, and live GSI `last_hits`/`gpm` for `hero_lh_per_min_norm`, `hero_nw_per_min_norm`, `hero_past60_gold_norm`), evaluate `v_hat = clamp(base_score + sum(tree.eval(&feats)), 0.0, 1400.0)`, and add a **delta-centered** terminal bonus `alpha_c2 * (v_hat - mean_v_hat_across_candidates)` so only spatial/timing advantages between candidate endpoints steer route selection.

### C3 LTR Handoff
- Reuse `tools/farm_model/artifacts/split_manifest_7.42a.json` and `tools/farm_model/data/farm_dataset_{pos1,pos2}_7.42a.npz` (`next_zone_idx`, `y_future30_gold`, `y_future60_gold`, `sample_weight`) to train `LambdaRank` candidate-route rankers in `rosh-replay-audit` with zero Train/Test leakage and guaranteed isolation of the 10 pinned CI golden matches.

---

## Stage C2 + C3 Integrated Results (`7.42a`, Zero Train-Serve Skew)

### Added Modules & CLI Subcommands
- **Pure-Rust `rosh-core` inference & zero-skew features**: `crates/rosh-core/src/farm_value_model.rs`
  - Reuses `rosh_core::fog_model::{GbdtNode, GbdtTree}`, flattened into a contiguous cache-local arena (`flat_nodes` + `tree_ranges`) for sub-20µs batch endpoint evaluation.
  - Strict load-time validation: enforces `"patch" == "7.42a"` (`TARGET_DOTA_PATCH`), `role`, `feature_dim == 58`, exact `feature_names` alignment, finite `base_score`/`output_clip_range`, and physical bounds on `PlannerWeights`.
  - Role routing & isolation: `SafeCarry` → Pos 1 model, `MidTempo` → Pos 2 model, `OfflaneCore` & all 6 `illusion_multi_hero_ids` (`[12, 61, 82, 89, 109, 113]`) → fallback to heuristic `end_position_potential`.
  - Embedded artifacts:
    - `assets/farm_value_pos1_7.42a.json` (`126.6 KB`, `184` depth-4 Huber trees, `farm-val-pos1-c2-zeroskew-v1-58d`)
    - `assets/farm_value_pos2_7.42a.json` (`97.2 KB`, `138` depth-4 trees, `farm-val-pos2-c2-zeroskew-v1-58d`)
    - `assets/farm_planner_weights_7.42a.json` (`9` physical parameters, Val-locked `alpha_c2_pos1 = 0.30, alpha_c2_pos2 = 0.30, time_discount_tau_secs = 45.0`, neutral `lane/camp/rune/danger`)
- **Zero-skew replay exporter / LTR / pro-eval**: `tools/replay_audit/src/farm_eval.rs` (`export-farm-experts`, `export-farm-ltr`, `eval-farm-pro`, `sweep-farm-val`)
  - Exports all 58 features directly through `rosh_core::farm_value_model::FarmValueTickCache::extract_features()` under strict causal Fog-of-War (`TacticalEngine`), `LaneWaveForecaster`, `CampStateTracker`, `HeroFarmProfile`, and rolling 60s `last_hits` (fixing C1's omniscient enemy-pressure, raw `lane_creeps`, `nw/min`, `past60_gold`, and `18.0` vs `24.0` heuristic cap skew).
- **Python C2/C3 scripts**: `build_index_for_rust.py`, `train_farm_value.py` (added `--locked-split`, `--export-parity`), `train_farm_ltr.py` (vectorized Listwise Softmax / Plackett-Luce LTR over 9 physical weights + LightGBM LambdaRank diagnostic ceiling).

### Zero-Skew C2 Offline Value Evaluation (Locked Match-Level Split, Unseen Test)
| Role & Split | Model | MAE (g) | RMSE (g) | R² | Spearman ρ | 2m-Clock ρ | Within-Traj ρ | Rust↔Py Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pos 1 Unseen Test** (`27m, n=2,323`) | Heuristic Baseline (`end_potential`) | 156.8 | — | 0.0199 | 0.2102 | — | — | — |
| **Pos 1 Unseen Test** (`27m, n=2,323`) | **C2 Zero-Skew GBDT (`184` trees)** | **142.0** | **185.2** | **0.1772** | **0.4466** | **0.2997** | **0.3801** | `< 0.0002g` |
| **Pos 1 Unseen Pro-Only** (`18m, n=1,626`) | **C2 Zero-Skew GBDT** | **149.2** | **193.1** | **0.1372** | **0.3925** | **0.1979** | — | — |
| **Pos 2 Unseen Test** (`27m, n=2,044`) | Heuristic Baseline (`end_potential`) | 156.7 | — | 0.0147 | 0.1018 | — | — | — |
| **Pos 2 Unseen Test** (`27m, n=2,044`) | **C2 Zero-Skew GBDT (`138` trees)** | **151.2** | **191.8** | **0.0793** | **0.2791** | **0.1851** | **0.2300** | `< 0.0002g` |
| **Pos 2 Unseen Pro-Only** (`17m, n=1,388`) | **C2 Zero-Skew GBDT** | **151.6** | **193.5** | **0.0959** | **0.3092** | **0.1797** | — | — |
| **Isolated `illusion_multi` OOD (Pos 2)** | `Broodmother, Meepo, Arc Warden` (`n=147`) | 235.7 | — | -0.3065 | 0.4890 | — | bias `-198.6g` | guarded |

### C3 LTR Findings & Val-Only Selection Discipline
- **Step-1 Listwise Softmax LTR (`167,930` TP-gated candidate rows, `219` matches, zero held-out)**:
  - Unseen Test Pos 1 (`3,490q`): Baseline `T1=21.0% T2=42.9% Z1=32.0%` → Phys LTR (9p) `T1=30.5% T2=54.1% Z1=45.3%` (LambdaRank diagnostic ceiling `T1=50.4% T2=74.2% Z1=65.4%`).
  - Unseen Test Pos 2 (`2,483q`): Baseline `T1=27.4% T2=49.0% Z1=40.6%` → Phys LTR (9p) `T1=35.5% T2=57.5% Z1=51.5%` (LambdaRank diagnostic ceiling `T1=47.3% T2=72.9% Z1=59.6%`).
- **65s TD-OPTW End-to-End Val Sweep (`val_match_ids` only, zero Test/held-out peeking)**:
  - Shrinking `time_discount_tau_secs` to `20..32s` boosted *myopic* Step-1 ranking, but broke cross-minute `:00` double-stacking (`ancient_and_large_stack_pull_hints_trigger_and_chain_double_clear`) and lowered Pos 1 Val Short-Horizon hit rate.
  - Locking `tau = 45.0, alpha_c2_pos1 = 0.30, alpha_c2_pos2 = 0.30` with neutral `lane/camp/rune/danger` weights preserves all `:53 -> :00` stack-pull chains while lifting Val GPM lift on **both** roles (Pos 1 `+30.6% → +31.3%`, Pos 2 `+33.8% → +34.2%`, `viol = 0`).

### Final End-to-End Unseen Pro Test Acceptance (`eval-farm-pro`, `pro_eval_final_c2c3_7.42a.json`)
| Role | Mode | Trans (Pro) | Top-1 | Top-2 | SH (2+1) | Pro S1 / SH | Camp S1 / SH | GPM Aligned vs Div (Lift) | Danger Viol | GBDT `us` | Solve `us` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pos 1** (`27m`) | `B_Baseline` (heur) | 1816 (1238) | 22.7% | 36.0% | 44.5% | 23.5% / 46.4% | 8.2% / 26.3% | 561 vs 432 (+30.0%) | 0 | 0.0 | 119.3 |
| **Pos 1** (`27m`) | **`C2_plus_C3_LTR`** | 1816 (1238) | 22.5% | 35.8% | 44.3% | 23.4% / 46.1% | 8.3% / 26.2% | 560 vs 432 (+29.7%) | **0** | **17.4** | **133.8** |
| **Pos 2** (`27m`) | `B_Baseline` (heur) | 1189 (800) | 23.0% | 32.0% | 36.1% | 23.6% / 37.0% | 8.8% / 23.7% | 434 vs 313 (+38.9%) | 0 | 0.0 | 110.4 |
| **Pos 2** (`27m`) | **`C2_plus_C3_LTR`** | 1189 (800) | **23.0%** | **32.0%** | **36.2%** | **23.8% / 37.1%** | **9.0% / 24.1%** | **435 vs 312 (+39.4%)** | **0** | **13.9** | **123.2** |

- **10-Match Pinned CI Golden Gate (`ci-gate`)**: **[PASS]** — Fog GBDT Top-1 `40.9/28.9/22.0%`, Top-2 `60.8/49.1/38.5%`, NLL `1.778/2.172/2.457`, Brier20 `0.8231`, ECE `0.0007`, Pre-Gank Lift `3.29x`; Planner Short-Horizon Zone Hit **`43.5%`** (vs `43.2%` baseline), `max_total/imm/anchor = 3/2/1`, `critical_danger_violations = 0`, `avg_solve_us = 136.1 us`, aligned vs diverged GPM `207 vs 140 (+47.9%)`; Danger-box jump reduction **`94.8%`** (`0.18/min`).

### Reproducible C2 + C3 Commands
```powershell
$geom = Join-Path $env:LOCALAPPDATA 'dota2rosh\dota2-rosh-assistant\data\cache\map_geometry_7.42a.json'
tools\fog_model\.venv\Scripts\python.exe tools\farm_model\build_index_for_rust.py prepare
cargo build --release -p rosh-replay-audit
target\release\rosh-replay-audit.exe export-farm-experts data\replay_audit_v4 $geom tools\farm_model\data\rust_export_targets_7.42a.json tools\farm_model\data\farm_zeroskew_features_7.42a.csv
tools\fog_model\.venv\Scripts\python.exe tools\farm_model\build_index_for_rust.py csv-to-npz tools\farm_model\data\farm_zeroskew_features_7.42a.csv
tools\fog_model\.venv\Scripts\python.exe -u tools\farm_model\train_farm_value.py --data-suffix _zeroskew --out-suffix _zeroskew --model-tag c2-zeroskew-v1-58d --locked-split tools\farm_model\artifacts\split_manifest_7.42a.json --export-parity tools\farm_model\artifacts\parity_vectors_zeroskew_7.42a.json --colsample 0.70 --reg-alpha 4.0
target\release\rosh-replay-audit.exe export-farm-ltr data\replay_audit_v4 $geom tools\farm_model\data\rust_role_manifest_7.42a.json tools\farm_model\artifacts\split_manifest_7.42a.json tools\farm_model\data\farm_ltr_candidates_v2_7.42a.csv
tools\fog_model\.venv\Scripts\python.exe -u tools\farm_model\train_farm_ltr.py --ltr-csv tools\farm_model\data\farm_ltr_candidates_v2_7.42a.csv
target\release\rosh-replay-audit.exe sweep-farm-val data\replay_audit_v4 $geom tools\farm_model\data\rust_role_manifest_7.42a.json tools\farm_model\artifacts\split_manifest_7.42a.json
target\release\rosh-replay-audit.exe eval-farm-pro data\replay_audit_v4 $geom tools\farm_model\data\rust_role_manifest_7.42a.json tools\farm_model\artifacts\split_manifest_7.42a.json tools\farm_model\artifacts\pro_eval_final_c2c3_7.42a.json
target\release\rosh-replay-audit.exe ci-gate benchmarks/golden_7.42a.json.gz benchmarks/baseline_7.42a.json
```
