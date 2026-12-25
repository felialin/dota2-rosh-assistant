# 7.42a Minimap Neural Detector & Zero-Shot Siamese Re-ID (`tools/minimap_ml`)

This pipeline trains, benchmarks, fine-tunes, and exports the two pure-Rust `tract-onnx` models embedded in `dota2-rosh-assistant`:

- `assets/models/minimap_detector.onnx` (`[1, 6, 256, 256] -> [1, 4, 64, 64]`): Class-agnostic CenterNet-FPN keypoint detector.
- `assets/models/icon_encoder.onnx` (`[1, 3, 32, 32] -> [1, 64]`): MobileFaceNet-GDC zero-shot Siamese metric encoder (supports new heroes, Arcanas, and Personas without retraining).

## 1. Synthetic Training from Local `7.42a` VPK Assets

```powershell
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\train.py --out-dir tools\minimap_ml\runs\v1
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\eval_and_export.py --run-dir tools\minimap_ml\runs\v1 --out-dir assets\models
```

## 2. Capture Real Live Dota 2 Frames (Foreground-Gated, Read-Only)

```powershell
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\capture_live_frames.py `
  --out-dir data\live_frames_sample --count 40 --interval 2.5 --wait-for-map
```

- `--wait-for-map`: Skips main-menu and loading-screen frames until the `7.42a` in-game minimap passes a 64×64 ZNCC check against the cached overview maps, and also saves `topbar_strip_mid.png` mid-capture to record the match roster.

## 3. Bootstrap & Evaluate Real-Frame Regression Manifest (`benchmark_real.py`)

```powershell
# Quick self-test verifying ONNX inference parity on unseen 7.42a synthetic scenes
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\benchmark_real.py self-test --scenes 30

# Bootstrap manifest.json with ONNX pseudo-labels (edit & mark verified=true)
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\benchmark_real.py init-manifest `
  --dir data\live_frames_sample --resolution 3840x2160 --tags live,4k

# Run fixed Sim-to-Real regression evaluation (overall + per-tag slices + failure list)
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\benchmark_real.py eval `
  --manifest data\live_frames_sample\manifest.json --verified-only --min-f1 85.0
```

## 4. Mixed Real + Synthetic Hard-Example Fine-Tuning (`finetune_real.py`)

Mixes verified real annotations with real-background copy-paste scenes (all training heroes stamped onto clean temporal-median real Dota 2 minimaps so real towers/Roshan/couriers/wards act as exact hard negatives) and fresh synthetic VPK scenes to prevent catastrophic forgetting on unseen heroes. Use `--det-only` to keep the zero-shot Siamese `icon_encoder.onnx` frozen while adapting `minimap_detector.onnx`, and `--val-manifest` for strictly unseen temporal validation & best-epoch selection:

```powershell
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\finetune_real.py `
  --manifest data\live_frames_sample\manifest_train.json `
  --val-manifest data\live_frames_sample\manifest_val.json `
  --real-bg-dir data\live_frames_sample\clean_backgrounds `
  --verified-only --det-only `
  --init-dir tools\minimap_ml\runs\v1 --out-dir tools\minimap_ml\runs\v2_det_only `
  --export-dir assets\models
```

## 5. Visual Lab ③: Interactive A/B Diff Workbench (`visual_diff.py`)

Generates a self-contained single-file interactive HTML report (`minimap_diff.html`, zero external CDN) comparing two ONNX detector/encoder configurations side-by-side with synchronized pan/zoom/crosshair, independent GT/TP/FN/FP/Det-FP layer toggles, tooltips, keyboard navigation (`←`/`→`), and per-object diffs (`Fixed FN` / `New FN` / `Fixed FP` / `New FP`).

```powershell
# Self-test on unseen 7.42a synthetic scenes (no real captures required)
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\visual_diff.py self-test `
  --scenes 12 --out data\visual_lab\minimap_demo\self_test_diff.html

# Compare two detector models on a verified 7.42a manifest
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\visual_diff.py eval-diff `
  --manifest data\live_spectator_742a\manifest_val.json `
  --before-det data\live_spectator_742a\staged_v2\minimap_detector.onnx `
  --after-det assets\models\minimap_detector.onnx `
  --before-label "staged_v2" --after-label "assets_v5" `
  --verified-only `
  --out data\visual_lab\minimap_demo\minimap_diff.html
```

Optional threshold overrides (`--det-thresh`, `--cos-thresh`, `--joint-thresh`, or per-side `--before-det-thresh` / `--after-det-thresh`, `--before-enc` / `--after-enc`, `--match-radius`, `--out-json`) are also supported. Both `manifest["patch"]` and `MapGeometry742a` are strictly checked against `7.42a`.
