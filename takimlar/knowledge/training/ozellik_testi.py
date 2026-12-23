"""Kartta çalışan numpy log-mel (src/ozellik.py) ile eğitimdeki torch log-mel'in aynı olduğunu denetler."""
import numpy as np
import torch

from ozellik_torch import LogMel, oz

rng = np.random.default_rng(0)
t = np.arange(oz.PENCERE_ORNEK) / oz.ORNEKLEME_HIZI
ornekler = [
    0.3 * np.sin(2 * np.pi * 180 * t) + 0.1 * np.sin(2 * np.pi * 360 * t),  # pervane harmoniği benzeri
    0.05 * rng.standard_normal(oz.PENCERE_ORNEK),                          # gürültü
    np.zeros(oz.PENCERE_ORNEK),                                            # sessizlik
]
lm = LogMel()
en_buyuk = 0.0
for s in ornekler:
    a = oz.log_mel(s)
    b = lm(torch.from_numpy(s.astype(np.float32))[None])[0, 0].numpy()
    assert a.shape == b.shape == (oz.N_MELS, oz.KARE_SAYISI), (a.shape, b.shape)
    en_buyuk = max(en_buyuk, float(np.abs(a - b).max()))
print(f"şekil {a.shape}, en büyük fark {en_buyuk:.2e}")
assert en_buyuk < 1e-3, "numpy ve torch log-mel farklı!"
print("TAMAM")
