"""kal-v6 kliplerinden nicemleme kontrol kümesi: her klipten sabit tohumla seçilen bir 0,5 s pencere.
Kalibrasyon (kalibrasyon_v6.npy) eğitim havuzundan geldiği için bu küme ondan bağımsızdır.
Kullanım: python kontrol_hazirla.py <takim_dizini> <kal-v6 dizini> <cikti.npz>"""
import csv
import sys
from pathlib import Path

import numpy as np

takim, kal, cikti = map(Path, sys.argv[1:4])
sys.path.insert(0, str(takim / "src"))
import ozellik  # noqa: E402
from cikarim import pencereler, wav_oku  # noqa: E402

rng = np.random.default_rng(20261220)
X, dosya, sinif, kaynak = [], [], [], []
with open(kal / "kalibrasyon.csv", newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        p = list(pencereler(wav_oku(kal / "ornekler" / r["dosya"])))
        X.append(ozellik.log_mel(p[rng.integers(len(p))])[None])
        dosya.append(r["dosya"]); sinif.append(r["sinif"]); kaynak.append(r["kaynak"])
X = np.stack(X).astype(np.float32)
np.savez(cikti, x=X, dosya=dosya, sinif=sinif, kaynak=kaynak)
print(X.shape, sum(s == "drone" for s in sinif), "drone")
