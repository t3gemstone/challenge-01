"""Yalnızca NORMAL sesle autoencoder eğitir, eşiği hesaplar, ONNX'e aktarır ve doğrular.

Kullanım:
  python3 training/egit.py --normal-klasor veri/egitim/normal [--csv-sr 42000] [--cikti model]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from model import AE, Cikarim            # noqa: E402
from ozellik import log_mel, ses_yukle, yamalar   # noqa: E402
from skor import klip_skoru              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal-klasor", required=True, help="yalnızca sağlam makine kayıtları (.wav/.csv)")
    ap.add_argument("--cikti", default=str(Path(__file__).resolve().parent.parent / "model"))
    ap.add_argument("--csv-sr", type=int, default=None)
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--dogrulama-orani", type=float, default=0.2, help="eşik için ayrılan dosya oranı")
    ap.add_argument("--yuzdelik", type=float, default=99.0, help="eşik = normal doğrulama skorlarının bu yüzdeliği")
    ap.add_argument("--batch-onnx", type=int, default=None, help="ONNX için sabit batch (TIDL için önerilir, ör. 32)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dosyalar = sorted(p for p in Path(a.normal_klasor).rglob("*") if p.suffix.lower() in (".wav", ".csv"))
    if len(dosyalar) < 5:
        sys.exit("En az ~5 normal kayıt gerekli.")
    rng = np.random.default_rng(a.seed)
    rng.shuffle(dosyalar)
    nv = max(2, int(len(dosyalar) * a.dogrulama_orani))
    dogr, egitim = dosyalar[:nv], dosyalar[nv:]
    print(f"{len(egitim)} egitim, {len(dogr)} dogrulama (esik) kaydi")

    ham = np.concatenate([yamalar(log_mel(ses_yukle(p, csv_sr=a.csv_sr))) for p in egitim])
    print("egitim yama sayisi:", len(ham))
    ae = AE(seed=a.seed)
    print("parametre sayisi:", ae.parametre_sayisi())
    ae.egit(ham, epoch=a.epoch, seed=a.seed)
    ae.kaydet(a.cikti)
    ae.onnx_yaz(Path(a.cikti) / "model.onnx", batch=a.batch_onnx)

    cik = Cikarim(a.cikti)
    skorlar = np.array([klip_skoru(cik, ses_yukle(p, csv_sr=a.csv_sr)) for p in dogr])
    ae.esik = float(np.percentile(skorlar, a.yuzdelik))
    ae.kaydet(a.cikti)
    # ONNX <-> numpy tutarlılık kontrolü
    ornek = ham[:64]
    fark = np.abs(Cikarim(a.cikti).yama_hatalari(ornek) - ae.hata(ornek)).max()
    print(f"esik (p{a.yuzdelik:g}) = {ae.esik:.4f} | ONNX-numpy maks. fark = {fark:.2e}")
    print("model yazildi:", a.cikti)


if __name__ == "__main__":
    main()
