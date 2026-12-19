"""Ön bilgili arama deneyi: GPS kesildiğinde son konum ±R metre biliniyorsa model ne kadar isabetli?

Her test karesi için arama yalnız "tahmini konum" çevresindeki R yarıçaplı karolarda yapılır.
Tahmini konum = gerçek konum + R/2'ye kadar rastgele kayma (ön bilginin kendisi de hatalı).
Kullanım: python training/onbilgi_deneyi.py <pc_test klasörü> <export_v2 klasörü>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from visloc import Gomucu, HaritaDB, haversine_m, onisleme_yukle, oturum_olustur  # noqa: E402

pc_test, export = Path(sys.argv[1]), Path(sys.argv[2])
model_dir = Path(__file__).resolve().parents[1] / "model"
cfg = onisleme_yukle(model_dir)
sess, sag = oturum_olustur(model_dir, "cpu")
g = Gomucu(sess, cfg)
rng = np.random.default_rng(0)
YARICAPLAR = [100, 200, 300, 500, 1000, None]

for reg in ["10", "11"]:
    e = pd.read_csv(pc_test / reg / "etiketler.csv")
    db = HaritaDB.yukle(export / f"harita_db_bolge_{reg}.npz")
    Q = [g.sorgu(Image.open(pc_test / reg / "ornekler" / f), tta=True) for f in e.dosya_adi]
    print(f"\n=== Bölge {reg}: {len(e)} kare, {len(db)} karo ===")
    print(f"{'ön bilgi':>10} | {'%<25 m':>7} | {'%<50 m':>7} | {'%<100 m':>8} | {'medyan':>8} | aday karo")
    for R in YARICAPLAR:
        hatalar, adaylar = [], []
        for q, la, lo in zip(Q, e.enlem.values, e.boylam.values):
            sims = (db.gomme @ q.T).max(axis=1)
            if R is None:
                m = np.ones(len(db), bool)
            else:
                ac, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, R / 2)
                pla = la + r * np.cos(ac) / 111320.0
                plo = lo + r * np.sin(ac) / (111320.0 * np.cos(np.radians(la)))
                m = haversine_m(pla, plo, db.lat, db.lon) <= R
            idx = np.nonzero(m)[0]
            j = idx[np.argmax(sims[idx])]
            hatalar.append(float(haversine_m(la, lo, db.lat[j], db.lon[j])))
            adaylar.append(len(idx))
        h = np.array(hatalar)
        etiket = "yok" if R is None else f"±{R} m"
        print(f"{etiket:>10} | {np.mean(h <= 25) * 100:7.1f} | {np.mean(h <= 50) * 100:7.1f} | "
              f"{np.mean(h <= 100) * 100:8.1f} | {np.median(h):6.0f} m | ~{int(np.median(adaylar))}")
