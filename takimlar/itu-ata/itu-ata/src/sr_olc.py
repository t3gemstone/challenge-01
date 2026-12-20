#!/usr/bin/env python3
"""QuickSR x2 hiz olcumu: C7x/MMA (TIDL) ile CPU karsilastirmasi.
  sudo bash -c '. /opt/t3-edgeai-env; python3 src/sr_olc.py'"""
import os, sys, time
import numpy as np
import onnxruntime as ort
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(KOK, "model", "sr", "quicksr_x2_360x480.onnx")
A = os.path.join(KOK, "model", "sr", "artifacts")
print("saglayicilar:", ort.get_available_providers())
rng = np.random.default_rng(0)
# dogal goruntuye benzer: yumusak gradyan + doku
yy, xx = np.mgrid[0:360, 0:480] / 480.0
img = np.stack([0.5 + 0.4 * np.sin(6 * xx + 3 * yy), 0.5 + 0.3 * np.cos(9 * yy), 0.4 + 0.3 * xx], 0)
x = np.clip(img + 0.05 * rng.standard_normal(img.shape), 0, 1).astype(np.float32)[None]

def olc(s, n):
    ad = s.get_inputs()[0].name
    s.run(None, {ad: x})
    t = []
    for _ in range(n):
        a = time.perf_counter(); y = s.run(None, {ad: x})[0]; t.append((time.perf_counter() - a) * 1000)
    return np.mean(t), np.percentile(t, 95), y

sonuc = {}
try:
    s = ort.InferenceSession(M, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                             provider_options=[{"artifacts_folder": A}, {}])
    print("aktif:", s.get_providers())
    if s.get_providers()[0] != "TIDLExecutionProvider":
        raise RuntimeError("TIDL saglayicisi yok (root + /opt/t3-edgeai-env gerekli)")
    m, p, yt = olc(s, 50)
    print(f"C7x/MMA (TIDL): ort {m:.1f} ms, p95 {p:.1f} ms  -> {1000/m:.1f} FPS")
    sonuc["tidl"] = yt
except Exception as e:
    print("TIDL HATA:", e)
s = ort.InferenceSession(M, providers=["CPUExecutionProvider"])
m, p, yc = olc(s, 3)
print(f"CPU (Cortex-A53): ort {m:.1f} ms, p95 {p:.1f} ms  -> {1000/m:.2f} FPS")
if "tidl" in sonuc:
    mse = float(np.mean((np.clip(sonuc["tidl"], 0, 1) - np.clip(yc, 0, 1)) ** 2))
    print(f"TIDL INT8 ile CPU float ciktisi arasi PSNR: {10*np.log10(1/max(mse,1e-12)):.1f} dB (ne kadar yuksekse o kadar ayni)")
