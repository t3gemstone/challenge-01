"""YAMNet embedding + kNN/Mahalanobis anomali modeli (yalnızca sağlam kayıtlarla).

  python3 training/egit_yamnet.py --normal-klasor veri/normal --yamnet-onnx yamnet.onnx --cikti model_yamnet
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from emb_skor import EmbSkor        # noqa: E402
from ozellik import ses_yukle       # noqa: E402


def egit(dosyalar, gomucu, yontem="knn", k=5, dogrulama_orani=0.2, yuzdelik=99.0, seed=0, csv_sr=None, log=print, bolme=None):
    """bolme=(egitim_listesi, dogrulama_listesi) verilirse rastgele bölme yapılmaz (ör. gürültülü kopyaları kaynak klibiyle aynı tarafta tutmak için)."""
    if bolme is not None:
        egt, dogr = list(bolme[0]), list(bolme[1])
    else:
        rng = np.random.default_rng(seed)
        dosyalar = list(dosyalar); rng.shuffle(dosyalar)
        nv = max(2, int(len(dosyalar) * dogrulama_orani))
        dogr, egt = dosyalar[:nv], dosyalar[nv:]
    log(f"{len(egt)} egitim, {len(dogr)} dogrulama (esik) kaydi")
    s = EmbSkor(gomucu, yontem, k)
    s.egit([gomucu(ses_yukle(p, csv_sr=csv_sr)) for p in egt])
    skorlar = np.array([s.skor(ses_yukle(p, csv_sr=csv_sr)) for p in dogr])
    s.esik = float(np.percentile(skorlar, yuzdelik))
    log(f"yontem={yontem} esik (p{yuzdelik:g}) = {s.esik:.4f}")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal-klasor", required=True)
    ap.add_argument("--yamnet-onnx", required=True)
    ap.add_argument("--cikti", default="model_yamnet")
    ap.add_argument("--yontem", choices=["knn", "mahalanobis"], default="knn")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--csv-sr", type=int, default=None)
    ap.add_argument("--yuzdelik", type=float, default=99.0)
    a = ap.parse_args()
    from yamnet import Gomucu
    dosyalar = sorted(p for p in Path(a.normal_klasor).rglob("*") if p.suffix.lower() in (".wav", ".csv"))
    if len(dosyalar) < 5:
        sys.exit("En az ~5 normal kayıt gerekli.")
    s = egit(dosyalar, Gomucu(a.yamnet_onnx), a.yontem, a.k, yuzdelik=a.yuzdelik, csv_sr=a.csv_sr)
    s.kaydet(a.cikti)
    shutil.copy(a.yamnet_onnx, Path(a.cikti) / "yamnet.onnx")
    print("model yazildi:", a.cikti)


if __name__ == "__main__":
    main()
