"""Aday pencere olasılıklarını float32 ve 16 bit TIDL (d0_16bit) ile karşılaştırır.
python karsilastir.py D1 D2 ...   (çalışma dizini: is/)"""
import sys

import numpy as np

f = np.load("float_p.npz")
d0 = np.load("d0_16bit_p.npz")
print(f"{'aday':<12}{'kal uyum':>9}{'kon uyum.5':>11}{'kon uyum.9':>11}{'16b uyum.9':>11}"
      f"{'max fark':>9}{'ort fark':>9}{'p99 fark':>9}")
for ad in ["d0_16bit"] + sys.argv[1:]:
    try:
        p = np.load(f"{ad}_p.npz")
    except FileNotFoundError:
        print(f"{ad:<12} (yok)")
        continue
    fark = np.abs(p["kon"] - f["kon"])
    print(f"{ad:<12}"
          f"{((p['kal'] > .5) == (f['kal'] > .5)).mean():>9.4f}"
          f"{((p['kon'] > .5) == (f['kon'] > .5)).mean():>11.4f}"
          f"{((p['kon'] > .9) == (f['kon'] > .9)).mean():>11.4f}"
          f"{((p['kon'] > .9) == (d0['kon'] > .9)).mean():>11.4f}"
          f"{fark.max():>9.3f}{fark.mean():>9.4f}{np.quantile(fark, .99):>9.3f}")
