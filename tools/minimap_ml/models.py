"""Pure-ONNX / tract-onnx-friendly lightweight neural architectures for Option A:

1. MinimapDetectorNet:
   Input:  [B, 6, 256, 256] (current minimap RGB + aligned static backdrop RGB in [0, 1])
   Output: [B, 4, 64, 64]   packed dense map:
             ch 0: center heatmap logit (sigmoid -> hero center probability)
             ch 1: sub-pixel offset dx logit (sigmoid -> [0, 1) within 4x4 cell)
             ch 2: sub-pixel offset dy logit (sigmoid -> [0, 1) within 4x4 cell)
             ch 3: normalized icon diameter logit (sigmoid * 40.0 -> px in [0, 40])
   ~230K params (<1 MB FP32 ONNX). Uses ONLY Conv2d, BatchNorm2d (folded on export),
   ReLU, Add, Upsample(nearest) -> 100% compatible with pure-Rust `tract-onnx`.

2. SiameseIconEncoder:
   Input:  [B, 3, 32, 32] (either canonical VPK template or scale-normalized minimap crop)
   Output: [B, 64]        L2-normalized appearance embedding
   Uses MobileFaceNet-style Global Depthwise Conv (4x4 GDC) to preserve spatial face
   layout (helmet/eyes/color-split) while staying tiny (~290K params, ~1.1 MB FP32 ONNX).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWSepBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, residual: bool = False):
        super().__init__()
        self.use_res = residual and (in_ch == out_ch) and (stride == 1)
        self.dw = ConvBNReLU(in_ch, in_ch, k=3, s=stride, p=1, groups=in_ch)
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw(self.dw(x))
        if self.use_res:
            out = out + x
        return self.act(out)


class MinimapDetectorNet(nn.Module):
    """Fast class-agnostic stride-4 (64x64) CenterNet-FPN hero icon detector for 256x256 minimaps.

    Compact (~118K params, ~470 KB FP32 ONNX) for ~8ms pure-Rust `tract-onnx` CPU latency,
    with 3x3 signed offset supervision for accurate sub-pixel center regression.
    """

    def __init__(self, fpn_ch: int = 64):
        super().__init__()
        # Stem: 256 -> 128 -> 64
        self.stem1 = ConvBNReLU(6, 32, k=3, s=2, p=1)          # 128x128
        self.stem2 = DWSepBlock(32, 48, stride=2)              # 64x64 (c2)
        self.c2_refine = DWSepBlock(48, 48, stride=1, residual=True)

        # Stage 3: 64 -> 32
        self.s3_down = DWSepBlock(48, 80, stride=2)
        self.s3_res1 = DWSepBlock(80, 80, stride=1, residual=True)
        self.s3_res2 = DWSepBlock(80, 80, stride=1, residual=True)

        # Stage 4: 32 -> 16
        self.s4_down = DWSepBlock(80, 128, stride=2)
        self.s4_res1 = DWSepBlock(128, 128, stride=1, residual=True)
        self.s4_res2 = DWSepBlock(128, 128, stride=1, residual=True)

        # Stage 5: 16 -> 8 (global context: fog, camera box, teamfights)
        self.s5_down = DWSepBlock(128, 160, stride=2)
        self.s5_res1 = DWSepBlock(160, 160, stride=1, residual=True)

        # Top-down FPN down to 64x64
        self.lat5 = ConvBNReLU(160, fpn_ch, k=1, s=1, p=0)
        self.lat4 = ConvBNReLU(128, fpn_ch, k=1, s=1, p=0)
        self.lat3 = ConvBNReLU(80, fpn_ch, k=1, s=1, p=0)
        self.lat2 = ConvBNReLU(48, fpn_ch, k=1, s=1, p=0)

        self.smooth4 = DWSepBlock(fpn_ch, fpn_ch, stride=1, residual=True)
        self.smooth3 = DWSepBlock(fpn_ch, fpn_ch, stride=1, residual=True)
        self.smooth2 = DWSepBlock(fpn_ch, fpn_ch, stride=1, residual=True)

        # Multi-task prediction head -> single packed [B, 4, 64, 64] tensor
        self.head_mid = DWSepBlock(fpn_ch, fpn_ch, stride=1, residual=True)
        self.head_out = nn.Conv2d(fpn_ch, 4, kernel_size=1, stride=1, padding=0, bias=True)

        # CenterNet standard focal-loss bias init (-2.19 -> sigmoid ~0.10) on heatmap channel 0
        nn.init.constant_(self.head_out.bias, 0.0)
        with torch.no_grad():
            self.head_out.bias[0] = -2.19
            self.head_out.bias[3] = 0.25  # ~22px default scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.stem1(x)
        c2 = self.c2_refine(self.stem2(c1))
        c3 = self.s3_res2(self.s3_res1(self.s3_down(c2)))
        c4 = self.s4_res2(self.s4_res1(self.s4_down(c3)))
        c5 = self.s5_res1(self.s5_down(c4))

        p5 = self.lat5(c5)
        p4 = self.smooth4(F.interpolate(p5, scale_factor=2.0, mode="nearest") + self.lat4(c4))
        p3 = self.smooth3(F.interpolate(p4, scale_factor=2.0, mode="nearest") + self.lat3(c3))
        p2 = self.smooth2(F.interpolate(p3, scale_factor=2.0, mode="nearest") + self.lat2(c2))

        return self.head_out(self.head_mid(p2))


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, k=3, s=stride, p=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class SiameseIconEncoder(nn.Module):
    """Shared Siamese 32x32 RGB hero-icon appearance encoder (MobileFaceNet-style GDC).

    Maps [B, 3, 32, 32] -> L2-normalized [B, 64] embedding (~355K params, ~1.4 MB FP32 ONNX).
    """

    def __init__(self, emb_dim: int = 64):
        super().__init__()
        self.stem = ConvBNReLU(3, 32, k=3, s=1, p=1)            # 32x32
        self.stage1 = nn.Sequential(
            ResBlock(32, 48, stride=2),                          # 16x16
            DWSepBlock(48, 48, stride=1, residual=True),
        )
        self.stage2 = nn.Sequential(
            ResBlock(48, 80, stride=2),                          # 8x8
            DWSepBlock(80, 80, stride=1, residual=True),
            DWSepBlock(80, 80, stride=1, residual=True),
        )
        self.stage3 = nn.Sequential(
            ResBlock(80, 112, stride=2),                         # 4x4
            DWSepBlock(112, 112, stride=1, residual=True),
            DWSepBlock(112, 112, stride=1, residual=True),
        )
        # Global Depthwise Convolution (GDC) preserves exact spatial layout (4x4 -> 1x1)
        self.gdc = nn.Sequential(
            nn.Conv2d(112, 112, kernel_size=4, stride=1, padding=0, groups=112, bias=False),
            nn.BatchNorm2d(112),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(112, emb_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.stem(x)
        f = self.stage1(f)
        f = self.stage2(f)
        f = self.stage3(f)
        f = self.proj(self.gdc(f))           # [B, emb_dim, 1, 1]
        f = f.reshape(f.shape[0], -1)        # [B, emb_dim]
        # Explicit L2 normalization using opset-13 friendly primitives (mul -> sum -> sqrt -> div)
        norm = torch.sqrt(torch.sum(f * f, dim=1, keepdim=True) + 1e-8)
        return f / norm


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
