"""Aynı kalibrasyon kliplerinde ONNX modellerini CPU ile karşılaştırır. Test setini açmaz."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from izinli import ozet, yukle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cikarim import ESIK, ORTALAMA_SN, DroneModeli, klip_alarmi


def metrik(satirlar):
    tp = sum(p and a for p, a in satirlar)
    fp = sum(not p and a for p, a in satirlar)
    fn = sum(p and not a for p, a in satirlar)
    tn = len(satirlar) - tp - fp - fn
    return dict(tp=tp, fn=fn, fp=fp, tn=tn,
                f1=round(2 * tp / (2 * tp + fp + fn), 5) if tp + fn else None,
                duyarlilik=round(tp / (tp + fn), 5) if tp + fn else None,
                yanlis_alarm=round(fp / (fp + tn), 5) if fp + tn else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--izinli", required=True, type=Path)
    ap.add_argument("--cikti", required=True, type=Path)
    ap.add_argument("--esik", type=float, default=ESIK)
    ap.add_argument("--ortalama-sn", type=float, default=ORTALAMA_SN)
    ap.add_argument("modeller", type=Path, nargs="+")
    a = ap.parse_args()
    x, kal, poz, kaynak, dosya, kimlik = yukle(a.izinli)
    klipler = []
    for no in np.unique(dosya[kal]):
        idx = np.flatnonzero((dosya == no) & kal)
        for bas in range(0, len(idx) - 19, 20):
            i = idx[bas]
            klipler.append((str(kaynak[i]), bool(poz[i]), idx[bas:bas + 20]))
    if len({p for _, p, _ in klipler}) != 2:
        ap.error("İki sınıftan 10 saniyelik kalibrasyon kaydı gerekli")
    rapor = dict(veri_id=kimlik, klip=len(klipler), esik=a.esik, ortalama_sn=a.ortalama_sn, modeller=[])
    for yol in a.modeller:
        model = DroneModeli(yol, artifacts=None, cpu=True)
        gruplar, tumu = {}, []
        for k, gercek, idx in klipler:
            p = [model.olasilik(x[i].astype(np.float32) / 32768) for i in idx]
            alarm, _ = klip_alarmi(p, a.esik, a.ortalama_sn)
            gruplar.setdefault(k, []).append((gercek, alarm))
            tumu.append((gercek, alarm))
        sonuc = dict(model=yol.name, sha256=ozet(yol), toplam=metrik(tumu),
                     kaynaklar={k: metrik(v) for k, v in gruplar.items()})
        print(json.dumps(sonuc, ensure_ascii=False), flush=True)
        rapor["modeller"].append(sonuc)
    with a.cikti.open("x", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
