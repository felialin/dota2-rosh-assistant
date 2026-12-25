# 7.42a Goal-Driven Conditional Spatiotemporal Fog Model (`tools/fog_model`)

This pipeline trains and calibrates the lightweight GBDT enemy-location & pre-gank danger model embedded in `crates/rosh-core` (`assets/fog_gbdt_7.42a.json`).

## Zero Train-Serve Feature Skew

The canonical 68-feature extractor (`extract_all_zone_features`), unified frame context builder (`FogFeatureContext::build`), and causal trajectory memory (`EnemyTrajectoryMemory`) live in `crates/rosh-core/src/fog_model.rs`. Offline training exports features directly through `rosh-replay-audit export-features` calling those exact Rust functions, so training features and live runtime features are bit-for-bit identical.

## Re-training / Scaling to Hundreds/Thousands of 7.42a Replays

1. **Download & parse fresh `7.42a` (`game_build >= 7045`) replays directly into compact `.json.gz` (auto-deleting `.dem`):**
   ```powershell
   uv venv tools\fog_model\.venv --python 3.13
   uv pip install --python tools\fog_model\.venv\Scripts\python.exe numpy scipy scikit-learn lightgbm zstandard pyarrow
   # Divine bracket (rank_tier 70..79) standard 5v5 replays -> .json.gz (~2.6 MB/match):
   tools\fog_model\.venv\Scripts\python.exe -u tools\fog_model\download_742a_replays.py `
     --target 300 --source public --min-rank 70 --max-rank 79 --workers 3 --delete-dem --max-seconds 5400
   # Curated Tier-1/2 Pos 1 (Ame/Yatoro/Satanic/...) & Pos 2 (Malr1ne/Nisha/bzm/...) 7.42a pro matches
   # with role/hero/weight provenance written to data\replay_audit_v4\pro_experts_manifest_7.42a.json:
   tools\fog_model\.venv\Scripts\python.exe -u tools\fog_model\download_742a_replays.py `
     --source pro-experts --pro-roles pos1,pos2 --target 80 --workers 3 --delete-dem
   # Optional: narrow to specific Pos 1 carries only (supports --dry-run-discover):
   tools\fog_model\.venv\Scripts\python.exe -u tools\fog_model\download_742a_replays.py `
     --source pro-experts --pro-roles pos1 --pro-players "Ame,Yatoro,Satanic" --dry-run-discover
   # Or parse an existing local .dem folder into .json.gz:
   cargo run --release -p rosh-replay-audit -- batch-export "<path-to-dem-dir>" data\replay_audit_v4 7045
   # Losslessly compress any older plain .json files in-place:
   cargo run --release -p rosh-replay-audit -- compress-dir data\replay_audit_v4
   ```
2. **Export canonical 68-dim spatiotemporal features (transparently reads `.json.gz`, configurable `stride` in seconds):**
   ```powershell
   $geom = "$env:LOCALAPPDATA\dota2rosh\dota2-rosh-assistant\data\cache\map_geometry_7.42a.json"
   cargo run --release -p rosh-replay-audit -- export-features data\replay_audit_v4 $geom data\replay_audit_v4\fog_features_7.42a_424m_v5.csv 4
   ```
3. **Train LightGBM (Stratified Pro+Divine split, Residual `init_score`, Short/Long Specialists, 4-fold OOF Stage-2, Zone-Level Pre-Gank; caches `.npz` and deletes CSV with `--delete-csv`, or loads `.npz` directly):**
   ```powershell
   tools\fog_model\.venv\Scripts\python.exe -u tools\fog_model\train_fog_gbdt.py `
     --csv data\replay_audit_v4\fog_features_7.42a_424m_v5.csv --delete-csv `
     --out assets\fog_gbdt_7.42a.json `
     --split-short-long --train-stage2 --train-zone-danger `
     --val-ratio 0.15 --test-ratio 0.10 `
     --num-boost-round 280 --max-depth 7 --num-leaves 47 --lr 0.065 `
     --min-child-samples 650 --reg-lambda 22.0 `
     --model-version gbdt-v5-424m-divine300-68d `
     --pin-test-matches 9162386948,9162672550,9162722117,9163277319,9163358442,9163360440,9163524088,9163567813,9163663819,9163695501
   ```
4. **Export Zero-Skew Dual-Head Zone-Danger + Victim-Unbiased Ambush features directly from live `TacticalEngine` and retrain both heads (keeps Stage-1/Stage-2 frozen):**
   ```powershell
   $geom = "$env:LOCALAPPDATA\dota2rosh\dota2-rosh-assistant\data\cache\map_geometry_7.42a.json"
   cargo run --release -p rosh-replay-audit -- export-zone-danger data\replay_audit_v4 $geom data\replay_audit_v4\zone_danger_zero_skew_424m.csv 4
   tools\fog_model\.venv\Scripts\python.exe -u tools\fog_model\train_fog_gbdt.py `
     --train-zero-skew-zone-csv data\replay_audit_v4\zone_danger_zero_skew_424m.csv --delete-csv `
     --reuse-stage1-json assets\fog_gbdt_7.42a.json --out assets\fog_gbdt_7.42a.json `
     --val-ratio 0.15 --test-ratio 0.10
   ```
5. **Run Validation Error-Slicing Diagnostics (accepts `.npz` directly) & Replay-in-the-Loop CI Gate before merging:**
   ```powershell
   tools\fog_model\.venv\Scripts\python.exe -u tools\fog_model\diagnose_fog_gbdt.py `
     --csv data\replay_audit_v4\fog_features_7.42a_424m_v5.npz `
     --model assets\fog_gbdt_7.42a.json
   cargo run --release -p rosh-replay-audit -- ci-gate benchmarks\golden_7.42a.json.gz benchmarks\baseline_7.42a.json
   ```
