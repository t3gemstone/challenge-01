#!/usr/bin/env python3
"""Classify every clip in test-seti/ with the MechEar model and write sonuc.json.

Uses the same inference code as the live application (mechear/engine.py: NumPy log-mel on the CPU,
network through ONNX Runtime). Needs only numpy and onnxruntime, which the reference environment
(/opt/t3-edgeai-env) already provides; WAV files are read with the standard library.

    python3 src/degerlendir.py --test-seti test-seti --sonuc out/sonuc.json [--provider cpu|tidl]

Main metric: macro F1 over the classes present in the test set. Accuracy and per-class F1 go to
ek_metrikler. Latency = log-mel + network per clip (4 s of audio), measured after one warm-up run.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import wave

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
from mechear.engine import Classifier  # noqa: E402
from mechear.metrics import confusion, f1_per_class, macro_f1  # noqa: E402

DEFAULT_MODEL = os.path.join(os.path.dirname(SRC), "model", "model.onnx")


def read_wav(path: str, sr: int) -> np.ndarray:
    """16-bit PCM WAV -> mono float32 in [-1, 1]."""
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getframerate() != sr:
            raise ValueError(f"{path}: expected 16-bit PCM at {sr} Hz")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        return x.reshape(-1, w.getnchannels()).mean(axis=1)


def fit(x: np.ndarray, n: int) -> np.ndarray:
    """Same rule as mechear.audio.fit_length: highest-energy crop, centred zero padding."""
    if len(x) > n:
        c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
        s = int(np.argmax(c[n:] - c[:-n]))
        return x[s:s + n]
    if len(x) < n:
        pad = n - len(x)
        return np.pad(x, (pad // 2, pad - pad // 2))
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--sonuc", required=True, help="path of sonuc.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--provider", default="cpu", choices=["cpu", "tidl"])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()

    tidl = {"artifacts_folder": os.path.join(os.path.dirname(a.model), "tidl_artifacts")}
    clf = Classifier(a.model, a.provider, a.threads, tidl)
    print(f"model: {a.model}  provider: {clf.provider}  {clf.note}", flush=True)

    root = os.path.join(a.test_seti, "goruntuler")
    order = [l.strip() for l in open(os.path.join(a.test_seti, "siniflar.txt"), encoding="utf-8") if l.strip()]
    if order != clf.classes:
        raise SystemExit(f"siniflar.txt {order} does not match the model's classes {clf.classes}")
    samples = [(os.path.join(root, c, f), i) for i, c in enumerate(order) if os.path.isdir(os.path.join(root, c))
               for f in sorted(os.listdir(os.path.join(root, c))) if f.lower().endswith(".wav")]
    if not samples:
        raise SystemExit(f"no .wav files under {root}")

    clf.predict(fit(read_wav(samples[0][0], clf.cfg.sample_rate), clf.n_samples))      # warm-up
    y, p, lat, feat, net, rows = [], [], [], [], [], []
    for path, label in samples:
        x = fit(read_wav(path, clf.cfg.sample_rate), clf.n_samples)
        t0 = time.perf_counter()
        prob, _, f_ms, n_ms = clf.predict(x)
        lat.append((time.perf_counter() - t0) * 1e3); feat.append(f_ms); net.append(n_ms)
        k = int(np.argmax(prob))
        y.append(label); p.append(k)
        rows.append([os.path.relpath(path, a.test_seti), order[label], order[k], f"{prob[k]:.4f}"])

    y, p, k = np.array(y), np.array(p), len(order)
    f1 = f1_per_class(y, p, k)
    present = np.bincount(y, minlength=k) > 0
    lat = np.array(lat)
    sonuc = {
        "metrik_adi": "macro-F1",
        "metrik_degeri": round(macro_f1(y, p, k), 4),
        "fps": round(1000.0 / float(lat.mean()), 2),
        "gecikme_ort_ms": round(float(lat.mean()), 3),
        "gecikme_p95_ms": round(float(np.percentile(lat, 95)), 3),
        "ornek_sayisi": int(len(y)),
        "ek_metrikler": {
            "accuracy": round(float((y == p).mean()), 4),
            "logmel_ort_ms": round(float(np.mean(feat)), 3),
            "ag_ort_ms": round(float(np.mean(net)), 3),
            "tidl_kullanildi": 1.0 if clf.provider == "TIDL" else 0.0,
            **{f"f1_{order[i]}": round(float(f1[i]), 4) for i in range(k) if present[i]},
        },
    }
    out = os.path.dirname(os.path.abspath(a.sonuc))
    os.makedirs(out, exist_ok=True)
    with open(a.sonuc, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "tahminler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["dosya", "gercek", "tahmin", "olasilik"]); w.writerows(rows)
    with open(os.path.join(out, "karisiklik_matrisi.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["gercek \\ tahmin", *order])
        for i, r in enumerate(confusion(y, p, k)):
            w.writerow([order[i], *r.tolist()])
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
