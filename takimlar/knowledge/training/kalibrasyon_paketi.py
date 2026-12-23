"""İzinli paket içindeki kalibrasyon kayıtlarını kart için hazırlar."""
import argparse
import csv
import wave
import json
from pathlib import Path

import numpy as np

from izinli import yukle, ozet


def hazirla(paket, hedef):
    x, kal, poz, kaynak, dosya, _ = yukle(paket)
    kayitlar = json.loads((paket / "kaynak.json").read_text(encoding="utf-8"))["kayitlar"]
    hedef.mkdir(parents=True)
    satirlar = []
    for no in np.unique(dosya[kal]):
        idx = np.flatnonzero((dosya == no) & kal)
        r = kayitlar[no]
        oturum = Path(r["dosya"]).stem.removeprefix(r["sinif"] + "_").rsplit("_", 2)[0]
        for b in range(0, len(idx) - 19, 20):
            parca = idx[b:b + 20]
            i = parca[0]
            sinif = "drone" if poz[i] else "drone_yok"
            ad = f"{sinif}/kal{len(satirlar):04d}.wav"
            yol = hedef / "ornekler" / ad
            yol.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(yol), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                w.writeframes(x[parca].tobytes())
            satirlar.append(dict(dosya=ad, sinif=sinif, alt_tur=r["sinif"], oturum=oturum,
                                 kaynak=kaynak[i], sha256=ozet(yol)))
    if {r["sinif"] for r in satirlar} != {"drone", "drone_yok"}:
        raise SystemExit("İki sınıfta da yeterli kalibrasyon kaydı olmalı")
    with (hedef / "kalibrasyon.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)
    print(f"{len(satirlar)} kalibrasyon klibi")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paket", type=Path)
    ap.add_argument("hedef", type=Path)
    a = ap.parse_args()
    hazirla(a.paket, a.hedef)
