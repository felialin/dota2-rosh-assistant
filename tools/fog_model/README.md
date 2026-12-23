# 7.42a Goal-Driven Conditional Spatiotemporal Fog Model (`tools/fog_model`)

This pipeline trains and calibrates the lightweight GBDT enemy-location & pre-gank danger model embedded in `crates/rosh-core` (`assets/fog_gbdt_7.42a.json`).

## Zero Train-Serve Feature Skew

The canonical 32-feature extractor (`extract_zone_features`) lives in `crates/rosh-core/src/fog_model.rs`. Offline training exports features directly through `rosh-replay-audit export-features` calling that exact Rust function, so training features and live runtime features are bit-for-bit identical.

## Re-training / Scaling to Thousands of 7.42a Replays

1. **Download & parse fresh `7.42a` (`game_build >= 7045`) pro replays (or batch-parse local `.dem` files):**
   ```powershell
   uv venv tools\fog_model\.venv --python 3.13
   uv pip install --python tools\fog_model\.venv\Scripts\python.exe numpy scipy scikit-learn lightgbm zstandard
   tools\fog_model\.venv\Scripts\python.exe tools\fog_model\download_742a_replays.py --count 30
   # Or parse an existing local .dem folder:
   cargo run --release -p rosh-replay-audit -- batch-export "<path-to-dem-dir>" data\replay_audit_v4 7045
   ```
2. **Export canonical 32-dim spatiotemporal features (causal player perspective):**
   ```powershell
   $geom = "$env:LOCALAPPDATA\dota2rosh\dota2-rosh-assistant\data\cache\map_geometry_7.42a.json"
   cargo run --release -p rosh-replay-audit -- export-features data\replay_audit_v4 $geom data\replay_audit_v4\fog_features_7.42a_44m.csv
   ```
3. **Train LightGBM (exact 18-zone Group Softmax Cross-Entropy) + Match-level Calibration (golden CI matches pinned in Held-Out Test by default):**
   ```powershell
   tools\fog_model\.venv\Scripts\python.exe tools\fog_model\train_fog_gbdt.py `
     --csv data\replay_audit_v4\fog_features_7.42a_44m.csv `
     --out assets\fog_gbdt_7.42a.json `
     --num-boost-round 220 --max-depth 5 --num-leaves 23 --lr 0.055 `
     --min-child-samples 500 --reg-lambda 18.0 `
     --pin-test-matches 9162386948,9162672550,9162722117
   ```
   For 500+ matches, consider `--num-boost-round 280 --num-leaves 31 --max-depth 5`.
4. **Verify against Replay-in-the-Loop CI Gate before merging:**
   ```powershell
   cargo run --release -p rosh-replay-audit -- ci-gate benchmarks\golden_7.42a.json.gz benchmarks\baseline_7.42a.json
   ```
