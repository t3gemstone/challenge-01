"""Kartta nicemleme adayı ölçümü (sudo + /opt/t3-edgeai-env).
  python3 kart_aday.py <model.onnx> <artifacts> <kontrol.npz> <cikti_on_ek> [--dongu 20000] [--debug 0]
1) Kontrol kümesinde (kal-v6, 1.035 pencere + 64 kalibrasyon) olasılıklar -> <on_ek>_p.npz
2) Gecikme: 10 ısınma + 300 ölçüm (yalnız model)
3) Kararlılık: --dongu kez çıkarım; her 1000'de ilerleme satırı (takılırsa dış timeout yakalar)."""
import argparse
import json
import sys
import time

import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("artifacts")
ap.add_argument("kontrol")
ap.add_argument("cikti")
ap.add_argument("--kal", default=None)
ap.add_argument("--dongu", type=int, default=20000)
ap.add_argument("--debug", type=int, default=0)
a = ap.parse_args()

sec = {"artifacts_folder": a.artifacts}
if a.debug:
    sec["debug_level"] = a.debug
s = ort.InferenceSession(a.model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                         provider_options=[sec, {}])
assert "TIDLExecutionProvider" in s.get_providers(), "TIDL acilmadi"
X = np.load(a.kontrol)["x"].astype(np.float32)
K = np.load(a.kal).astype(np.float32) if a.kal else X[:0]
if s.get_inputs()[0].shape[2] == 51:  # transpoze model
    X = np.ascontiguousarray(X.transpose(0, 1, 3, 2))
    K = np.ascontiguousarray(K.transpose(0, 1, 3, 2))


def p_drone(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def kos(V):
    return p_drone(np.concatenate([s.run(None, {"mel": V[i:i + 1]})[0] for i in range(len(V))])) if len(V) else V


if a.debug:
    kos(X[:3])
    sys.exit(0)
t0 = time.time()
np.savez(a.cikti + "_p.npz", kon=kos(X), kal=kos(K))
print(f"kontrol bitti {time.time() - t0:.1f} s", flush=True)
if a.debug:
    sys.exit(0)

for i in range(10):
    s.run(None, {"mel": X[i:i + 1]})
sure = []
for i in range(300):
    t = time.perf_counter()
    s.run(None, {"mel": X[i % len(X):i % len(X) + 1]})
    sure.append((time.perf_counter() - t) * 1000)
sure = np.array(sure)
r = {"ort_ms": round(float(sure.mean()), 3), "p95_ms": round(float(np.quantile(sure, .95)), 3),
     "en_cok_ms": round(float(sure.max()), 3)}
print(json.dumps(r), flush=True)

t0 = time.time()
for i in range(a.dongu):
    s.run(None, {"mel": X[i % len(X):i % len(X) + 1]})
    if (i + 1) % 1000 == 0:
        print(f"dongu {i + 1} {time.time() - t0:.1f} s", flush=True)
r["dongu"] = a.dongu
r["dongu_sn"] = round(time.time() - t0, 1)
json.dump(r, open(a.cikti + "_hiz.json", "w"))
print("TAMAM", json.dumps(r), flush=True)
