"""PdM (Mendeley j4yr5fmhv4) üzerinde AE, YAMNet+kNN ve YAMNet+Mahalanobis karşılaştırması.
İki protokol: P1 = sağlam dosyalar rastgele bölünür; P2 = eğitim M1+M2, test sağlam M3 (görülmemiş motor).
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from egit_yamnet import egit as egit_emb            # noqa: E402
from model import AE                                 # noqa: E402
from ozellik import log_mel, ses_yukle, yamalar      # noqa: E402
from skor import auc                                 # noqa: E402
from yamnet import Gomucu                            # noqa: E402


def bilgi(p):
    s = p.parts
    return {"sinif": s[-3 + 0 - 1] if False else p.parent.parent.name, "motor": p.parent.name, "dosya": p}


def ae_egit(dosyalar, seed=0, epoch=40):
    rng = random.Random(seed); d = list(dosyalar); rng.shuffle(d)
    nv = max(2, int(len(d) * 0.2)); dog, egt = d[:nv], d[nv:]
    ham = np.concatenate([yamalar(log_mel(ses_yukle(p))) for p in egt])
    ae = AE(seed=seed); ae.egit(ham, epoch=epoch, log=lambda *_: None)
    def sk(p): return float(ae.hata(yamalar(log_mel(ses_yukle(p)))).mean())
    ae.esik = float(np.percentile([sk(p) for p in dog], 99))
    return sk, ae.esik


def rapor(ad, sk, esik, test_normal, test_ab):
    sn = [sk(p) for p in test_normal]
    sa = {k: [sk(p) for p in v] for k, v in test_ab.items()}
    tum = [x for v in sa.values() for x in v]
    y = [0] * len(sn) + [1] * len(tum)
    out = f"{ad:24s} AUC={auc(y, sn + tum):.3f}"
    for k, v in sa.items():
        out += f" | {k}={auc([0]*len(sn)+[1]*len(v), sn+v):.3f}"
    tp = sum(x > esik for x in tum); fp = sum(x > esik for x in sn)
    out += f" | esik: arızalı yakalanan {tp}/{len(tum)}, yanlış alarm {fp}/{len(sn)}"
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kok", required=True, help="…/BLDC_sound_data")
    ap.add_argument("--yamnet-onnx", required=True)
    a = ap.parse_args()
    kok = Path(a.kok)
    saglam = sorted((kok / "Healthy").rglob("*.wav"))
    ab = {"Propeller": sorted((kok / "Propeller").rglob("*.wav")), "Bearing": sorted((kok / "Bearing").rglob("*.wav"))}
    gom = Gomucu(a.yamnet_onnx)
    protokoller = {}
    r = random.Random(0); s = saglam[:]; r.shuffle(s); nt = int(len(s) * 0.3)
    protokoller["P1 rastgele dosya"] = (s[nt:], s[:nt])
    protokoller["P2 görülmemiş motor (M3)"] = ([p for p in saglam if p.parent.name != "M3"], [p for p in saglam if p.parent.name == "M3"])
    for ad, (egt, tst) in protokoller.items():
        print(f"\n=== {ad}: eğitim {len(egt)} sağlam, test {len(tst)} sağlam + {sum(len(v) for v in ab.values())} arızalı")
        sk, es = ae_egit(egt); rapor("autoencoder", sk, es, tst, ab)
        for y in ("knn", "mahalanobis"):
            m = egit_emb(egt, gom, y, log=lambda *_: None); rapor("YAMNet+" + y, m.skor, m.esik, tst, ab) if False else rapor("YAMNet+" + y, lambda p, m=m: m.skor(ses_yukle(p)), m.esik, tst, ab)


if __name__ == "__main__":
    main()
