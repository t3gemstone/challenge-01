"""
XFeat omurgasini T3-GEM-O1 / TIDL SDK 11.00 icin %100 saf-TIDL ONNX'e aktarir:
- ReduceMean (griye cevirme), InstanceNormalization ve 8x8 _unfold2d (64 Slice) CPU on-islemeye alinir.
- ONNX grafi yalnizca Conv + Relu + Add + Resize + AveragePool + Sigmoid (~57 dugum) icerir.
- Orijinal PyTorch XFeat.net(rgb) ile birebir sayisal parite dogrulanir.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)


def preprocess_xfeat_cpu(rgb_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Orijinal XFeat.net icindeki griye cevirme + InstanceNorm2d(eps=1e-5) + 8x8 unfold2d islemlerinin
    CPU (numpy) birebir esdegeri (< 0.2 ms).
    rgb_nchw: (1, 3, H, W) float32 [0..1]
    """
    gray = rgb_nchw.mean(axis=1, keepdims=True)  # (1, 1, H, W)
    mean = gray.mean(axis=(2, 3), keepdims=True)
    var = gray.var(axis=(2, 3), keepdims=True)
    x_norm = ((gray - mean) / np.sqrt(var + 1e-5)).astype(np.float32)

    # 8x8 pixel unshuffle: (1, 1, H, W) -> (1, 64, H/8, W/8)
    B, C, H, W = x_norm.shape
    ws = 8
    x_unfold = (
        x_norm.reshape(B, C, H // ws, ws, W // ws, ws)
        .transpose(0, 1, 3, 5, 2, 4)
        .reshape(B, C * ws * ws, H // ws, W // ws)
        .astype(np.float32)
    )
    return x_norm, x_unfold


class XFeatTIDL(nn.Module):
    """T3-GEM-O1 TIDL SDK 11.00 icin %100 saf Conv+Relu+Add+Resize+Pool+Sigmoid grafi."""
    def __init__(self, net):
        super().__init__()
        self.block1 = net.block1
        # Orijinal skip1 = AvgPool2d(4, stride=4) + Conv1x1. TIDL AveragePool yalnız 1x1/2x2/3x3 çekirdek için
        # doğrulanmış (edgeai-tidl-tools docs/operators.md) -> 4x4/s4 yerine birebir eşdeğer iki 2x2/s2 havuz.
        self.skip1 = nn.Sequential(nn.AvgPool2d(2, stride=2), nn.AvgPool2d(2, stride=2), net.skip1[1])
        self.block2 = net.block2
        self.block3 = net.block3
        self.block4 = net.block4
        self.block5 = net.block5
        self.block_fusion = net.block_fusion
        self.heatmap_head = net.heatmap_head
        self.keypoint_head = net.keypoint_head

    def forward(self, x_norm, x_unfold):
        x1 = self.block1(x_norm)
        x2 = self.block2(x1 + self.skip1(x_norm))
        x3 = self.block3(x2)
        x4 = self.block4(x3)
        x5 = self.block5(x4)

        # size=(32,32) ONNX'te Shape->Slice->Concat (dinamik boyut) üretiyordu; TIDL bunları CPU'ya düşürüp
        # grafı bölebilir. Sabit ölçek katsayısı -> Resize'a sabit 'scales' girdisi, Shape düğümü yok.
        x4_up = F.interpolate(x4, scale_factor=2.0, mode="bilinear", align_corners=False, recompute_scale_factor=False)
        x5_up = F.interpolate(x5, scale_factor=4.0, mode="bilinear", align_corners=False, recompute_scale_factor=False)
        feats = self.block_fusion(x3 + x4_up + x5_up)

        heatmap = self.heatmap_head(feats)
        keypoints = self.keypoint_head(x_unfold)
        return feats, keypoints, heatmap


def main():
    xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=512, trust_repo=True)
    xfeat.dev = torch.device("cpu")
    net = xfeat.net.to("cpu").eval()

    tidl_mod = XFeatTIDL(net).eval()

    rng = np.random.default_rng(0)
    rgb_np = rng.random((1, 3, 256, 256), dtype=np.float32)
    x_norm_np, x_unfold_np = preprocess_xfeat_cpu(rgb_np)

    out_path = Path(r"c:\Users\enim_\OneDrive\Desktop\SHSv2\01_Goruntu_Gudum\gemstone\takim\model\xfeat_tidl_256.onnx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        tidl_mod,
        (torch.from_numpy(x_norm_np), torch.from_numpy(x_unfold_np)),
        str(out_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["x_norm", "x_unfold"],
        output_names=["feats", "keypoints", "heatmap"],
        dynamo=False,
    )

    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)

    ops = Counter(n.op_type for n in m.graph.node)
    print(f"[ONNX] Kaydedildi: {out_path} ({out_path.stat().st_size / 1024**2:.2f} MB)")
    print(f"[ONNX] Toplam dugum: {len(m.graph.node)} (onceki ham XFeat: 530 dugum!)")
    print("[ONNX] Operator dagilimi:")
    for op, cnt in ops.most_common():
        print(f"  - {op:16s}: {cnt}")

    # Orijinal PyTorch XFeat.net(rgb) vs CPU on-isleme + ONNX Runtime parite dogrulamasi
    with torch.no_grad():
        pt_outs = [t.numpy() for t in net(torch.from_numpy(rgb_np))]

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"x_norm": x_norm_np, "x_unfold": x_unfold_np})

    for name, p, o in zip(["feats", "keypoints", "heatmap"], pt_outs, ort_outs):
        diff = float(np.max(np.abs(p - o)))
        print(f"[PARITE] {name:10s} shape={o.shape} | max_abs_diff={diff:.2e}")


if __name__ == "__main__":
    main()
