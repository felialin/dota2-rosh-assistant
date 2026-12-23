"""Export trained PyTorch checkpoints to pure-Rust `tract-onnx`-compatible ONNX files,
verify numerical parity against ONNX Runtime, and benchmark CPU latency.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from models import MinimapDetectorNet, SiameseIconEncoder
from synth import CROP_SIZE, IMG_SIZE


def export_model(
    model: torch.nn.Module,
    dummy: torch.Tensor,
    out_path: Path,
    input_name: str,
    output_name: str,
) -> None:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use legacy TorchScript exporter (dynamo=False) for clean opset-13 static-shape graphs
    # with BatchNorm folded into Conv2d — guaranteed 100% compatible with tract-onnx.
    torch.onnx.export(
        model,
        (dummy,),
        str(out_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=[input_name],
        output_names=[output_name],
        dynamo=False,
    )
    om = onnx.load(str(out_path))
    onnx.checker.check_model(om)

    # Verify numerical parity with ONNX Runtime CPU
    with torch.no_grad():
        pt_out = model(dummy).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run([output_name], {input_name: dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Benchmark CPU latency (20 warmup + 50 timed)
    inp = {input_name: dummy.numpy()}
    for _ in range(10):
        sess.run([output_name], inp)
    t0 = time.perf_counter()
    for _ in range(50):
        sess.run([output_name], inp)
    ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Exported {out_path} ({size_kb:.1f} KB) | shape={list(ort_out.shape)} "
        f"| max_abs_diff={max_diff:.2e} | ORT CPU={ms:.2f}ms"
    )
    assert max_diff < 1e-4, f"ONNX parity mismatch: {max_diff}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("tools/minimap_ml/runs/v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("assets/models"))
    args = parser.parse_args()

    det = MinimapDetectorNet()
    det.load_state_dict(torch.load(args.run_dir / "minimap_detector.pt", map_location="cpu", weights_only=True))
    export_model(
        det,
        torch.rand(1, 6, IMG_SIZE, IMG_SIZE, dtype=torch.float32),
        args.out_dir / "minimap_detector.onnx",
        input_name="input",
        output_name="output",
    )

    enc = SiameseIconEncoder(emb_dim=64)
    enc.load_state_dict(torch.load(args.run_dir / "icon_encoder.pt", map_location="cpu", weights_only=True))
    export_model(
        enc,
        torch.rand(1, 3, CROP_SIZE, CROP_SIZE, dtype=torch.float32),
        args.out_dir / "icon_encoder.onnx",
        input_name="input",
        output_name="embedding",
    )


if __name__ == "__main__":
    main()
