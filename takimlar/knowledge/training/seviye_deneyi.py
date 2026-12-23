"""Giriş seviyesi ve sınırlı kazanç karşılaştırması. Yalnız kalibrasyon oturumları."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from kayitlar import kayitlari_listele

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cikarim import DroneModeli, sinirli_kazanc, klip_alarmi, pencereler, wav_oku


def main():
    model = DroneModeli(cpu=True)
    kaynaklar = {"glasgow_ccby", "fsd50k", "itu_aris_ccby", "ddl_surrey_ccby"}
    sayac = {f"{db} dB {ad}": Counter() for db in (0, -20) for ad in ("temel", "kazanç")}
    adet = Counter()
    ozet = hashlib.sha256()
    for k in kayitlari_listele(uyar=False):
        if k.kullanim != "kalibrasyon" or k.kaynak not in kaynaklar:
            continue
        x = wav_oku(k.yol)
        for i in range(0, len(x) - 159999, 160000):
            klip = x[i:i + 160000]
            ozet.update(klip.astype("<f4").tobytes())
            adet[k.kaynak] += 1
            for db in (0, -20):
                ham, aday = [], []
                for p in pencereler(klip * (10 ** (db / 20))):
                    ham.append(model.olasilik(p))
                    q = sinirli_kazanc(p)
                    aday.append(ham[-1] if np.array_equal(p, q) else model.olasilik(q))
                for ad, dizi in (("temel", ham), ("kazanç", aday)):
                    alarm, _ = klip_alarmi(dizi)
                    hucre = ("TP" if alarm else "FN") if k.pozitif else ("FP" if alarm else "TN")
                    sayac[f"{db} dB {ad}"][hucre] += 1
    if set(adet) != kaynaklar:
        raise SystemExit(f"Eksik kalibrasyon kaynakları: {kaynaklar - set(adet)}")
    print(json.dumps(dict(klip=adet, ses_sha256=ozet.hexdigest(), sonuc=sayac),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
