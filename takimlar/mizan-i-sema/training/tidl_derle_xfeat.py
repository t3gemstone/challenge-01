#!/usr/bin/env python3
"""
SHS-VisNav — xfeat_tidl_256.onnx -> TI AM67A (T3-GEM-O1) TIDL SDK 11.00 derleme betigi.
WSL2 Ubuntu 22.04 + edgeai-tidl-tools 11_00_06_00 (SOC=am67a) ortaminda calisir.
Kalibrasyon goruntuleri yalnizca egitim/dogrulama bolgelerinden (01-06, 08-09) secilir;
Bolge 10 ve 11 test setine asla dokunulmaz (sifir veri sizintisi).
"""
import argparse
import glob
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import shape_inference
import onnxruntime as ort


def preprocess_xfeat_cpu(rgb_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RGB (256, 256, 3) uint8 -> (x_norm, x_unfold) float32."""
    if rgb_uint8.shape[:2] != (256, 256):
        rgb_uint8 = cv2.resize(rgb_uint8, (256, 256), interpolation=cv2.INTER_AREA)
    rgb = rgb_uint8.astype(np.float32) / 255.0
    gray = rgb.mean(axis=2, keepdims=False)[None, None, :, :]  # (1, 1, 256, 256)
    mean = gray.mean(axis=(2, 3), keepdims=True)
    var = gray.var(axis=(2, 3), keepdims=True)
    x_norm = ((gray - mean) / np.sqrt(var + 1e-5)).astype(np.float32)
    ws = 8
    x_unfold = (
        x_norm.reshape(1, 1, 256 // ws, ws, 256 // ws, ws)
        .transpose(0, 1, 3, 5, 2, 4)
        .reshape(1, 64, 32, 32)
        .astype(np.float32)
    )
    return x_norm, x_unfold


def topla_kalibrasyon_goruntuleri(cache_dir: str, n_toplam: int = 40) -> list[str]:
    """Bolge 01-06, 08-09 icinden dengeli drone + uydu kalibrasyon kareleri secer."""
    bolgeler = ["01", "02", "03", "04", "05", "06", "08", "09"]
    secilen: list[str] = []
    hedef_per_tip = max(1, n_toplam // (len(bolgeler) * 2))
    for b in bolgeler:
        for alt in ("drone", "sat"):
            desen = os.path.join(cache_dir, b, alt, "*.jpg")
            dosyalar = sorted(glob.glob(desen))
            if not dosyalar:
                desen = os.path.join(cache_dir, b, alt, "*.png")
                dosyalar = sorted(glob.glob(desen))
            if not dosyalar:
                continue
            adim = max(1, len(dosyalar) // (hedef_per_tip + 1))
            secilen.extend(dosyalar[::adim][:hedef_per_tip])
    return secilen[:n_toplam]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True, help="xfeat_tidl_256.onnx yolu")
    p.add_argument("--artifacts", required=True, help="Cikti artifacts klasoru (bosaltilir)")
    p.add_argument("--cache", default="/mnt/c/Users/enim_/visloc_yerel/cache_v2")
    p.add_argument("--tensor-bits", type=int, default=8, choices=[8, 16])
    p.add_argument("--accuracy-level", type=int, default=0, choices=[0, 1])
    p.add_argument("--calib-frames", type=int, default=12)
    p.add_argument("--calib-iters", type=int, default=5)
    args = p.parse_args()

    tidl_tools_path = os.environ.get("TIDL_TOOLS_PATH")
    if not tidl_tools_path or not os.path.isdir(tidl_tools_path):
        raise RuntimeError("TIDL_TOOLS_PATH tanimli degil! Once `source setup_env.sh am67a` calistirin.")

    if os.path.exists(args.artifacts):
        shutil.rmtree(args.artifacts)
    os.makedirs(args.artifacts, exist_ok=True)

    goruntuler = topla_kalibrasyon_goruntuleri(args.cache, args.calib_frames)
    if len(goruntuler) < 8:
        raise RuntimeError(f"Yeterli kalibrasyon goruntusu bulunamadi: {len(goruntuler)}")
    print(f"[TIDL] Model: {args.onnx}")
    print(f"[TIDL] Artifacts: {args.artifacts} | tensor_bits={args.tensor_bits}")
    print(f"[TIDL] Kalibrasyon goruntu sayisi: {len(goruntuler)} (Bolge 10/11 haric)")

    compile_options = {
        "tidl_tools_path": tidl_tools_path,
        "artifacts_folder": args.artifacts,
        "tensor_bits": args.tensor_bits,
        "accuracy_level": args.accuracy_level,
        "deny_list:layer_type": "Sigmoid",
        "debug_level": 1,
        "advanced_options:calibration_frames": len(goruntuler),
        "advanced_options:calibration_iterations": args.calib_iters,
    }

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1

    # TIDL tum ara tensor sekillerinin sabit ve value_info icinde olmasini zorunlu kilar
    m = onnx.load(args.onnx)
    for inp in m.graph.input:
        dims = []
        for d in inp.type.tensor_type.shape.dim:
            if d.dim_param:
                d.ClearField("dim_param")
                d.dim_value = 1
            dims.append(d.dim_value)
        print(f"[ONNX] Input {inp.name}: {dims}")
    m = shape_inference.infer_shapes(m)
    inferred_onnx = os.path.join(args.artifacts, "..", "xfeat_tidl_256_inferred.onnx")
    onnx.save(m, inferred_onnx)
    print(f"[ONNX] shape_inference tamamlandi: value_info={len(m.graph.value_info)} -> {inferred_onnx}")

    t0 = time.time()
    sess = ort.InferenceSession(
        inferred_onnx,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[compile_options, {}],
        sess_options=so,
    )

    for i, yol in enumerate(goruntuler):
        bgr = cv2.imread(yol)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x_norm, x_unfold = preprocess_xfeat_cpu(rgb)
        outs = sess.run(None, {"x_norm": x_norm, "x_unfold": x_unfold})
        if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(goruntuler):
            print(f"  [{i+1:02d}/{len(goruntuler)}] feats={outs[0].shape} kpts={outs[1].shape} hm={outs[2].shape}")

    del sess
    dt = time.time() - t0
    print(f"\n[TIDL] Derleme tamamlandi ({dt:.1f} sn) -> {args.artifacts}")
    for root, _, files in os.walk(args.artifacts):
        for fn in sorted(files):
            fp = Path(root) / fn
            rel = fp.relative_to(args.artifacts)
            print(f"  {rel} ({fp.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
