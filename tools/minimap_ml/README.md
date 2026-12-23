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
  --out-dir data\live_frames_sample --count 30 --interval 2.0
```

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

Mixes verified real annotations with 70% fresh synthetic VPK scenes to prevent catastrophic forgetting on unseen heroes:

```powershell
tools\minimap_ml\.venv\Scripts\python.exe tools\minimap_ml\finetune_real.py `
  --manifest data\live_frames_sample\manifest.json --verified-only `
  --init-dir tools\minimap_ml\runs\v1 --out-dir tools\minimap_ml\runs\v2_real `
  --export-dir assets\models
```
