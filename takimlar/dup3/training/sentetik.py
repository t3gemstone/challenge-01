"""SADECE PİPELİNE TESTİ için sentetik 'motor sesi' üretir. Gerçek veri yerine geçmez."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SR = 16000


def klip(anormal, rng, sure=10.0):
    t = np.arange(int(SR * sure)) / SR
    f0 = rng.uniform(95, 105)
    x = sum((1.0 / h) * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6.28)) for h in range(1, 8))
    x = x + 0.3 * rng.standard_normal(len(t))
    if anormal:
        x += 0.35 * np.sin(2 * np.pi * (f0 * 3.37) * t)             # fazladan harmonik
        imp = (rng.random(len(t)) < 0.0015).astype(float)           # yatak darbeleri
        x += 4.0 * np.convolve(imp, np.exp(-np.arange(80) / 12.0), "same")
    x = x / (np.abs(x).max() * 1.1)
    return (x * 32767).astype(np.int16)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--egitim", type=int, default=30)
    ap.add_argument("--test", type=int, default=10)
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    k = Path(a.cikti)
    for yol, n, an in [("egitim/normal", a.egitim, False), ("test/normal", a.test, False), ("test/abnormal", a.test, True)]:
        (k / yol).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            wavfile.write(k / yol / f"{i:03d}.wav", SR, klip(an, rng))
    print("sentetik veri yazildi:", k)
