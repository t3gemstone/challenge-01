"""Birleşik model: kendi autoencoder'ımız + YAMNet-kNN (yalnızca sağlam kayıtlarla).
  python3 training/egit_birlesik.py --normal-klasor veri/egitim/normal --yamnet-onnx yamnet.onnx --cikti model
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from egit_yamnet import egit as egit_emb   # noqa: E402
from model import AE, Cikarim              # noqa: E402
from ozellik import log_mel, ses_yukle, yamalar   # noqa: E402
from skor import klip_skoru                # noqa: E402


def ae_egit(dosyalar, cikti, epoch=40, yuzdelik=99.0, seed=0, batch_onnx=None, csv_sr=None, bolme=None):
    if bolme is not None:
        egt, dog = list(bolme[0]), list(bolme[1])
    else:
        d = list(dosyalar); np.random.default_rng(seed).shuffle(d)
        nv = max(2, int(len(d) * 0.2)); dog, egt = d[:nv], d[nv:]
    ham = np.concatenate([yamalar(log_mel(ses_yukle(p, csv_sr=csv_sr))) for p in egt])
    ae = AE(seed=seed); ae.egit(ham, epoch=epoch, seed=seed, log=lambda *_: None)
    ae.kaydet(cikti)
    try:
        ae.onnx_yaz(Path(cikti) / "model.onnx", batch=batch_onnx)
    except ImportError:
        print("UYARI: onnx paketi yok, model.onnx yazılmadı (numpy ile çalışır)")
    cik = Cikarim(cikti)
    ae.esik = float(np.percentile([klip_skoru(cik, ses_yukle(p, csv_sr=csv_sr)) for p in dog], yuzdelik))
    ae.kaydet(cikti)
    return ae.esik


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal-klasor", required=True)
    ap.add_argument("--yamnet-onnx", required=True)
    ap.add_argument("--cikti", default="model")
    ap.add_argument("--kural", choices=["max", "ortalama"], default="max")
    ap.add_argument("--batch-onnx", type=int, default=None)
    ap.add_argument("--csv-sr", type=int, default=None)
    ap.add_argument("--epoch", type=int, default=40)
    a = ap.parse_args()
    from yamnet import Gomucu
    dosyalar = sorted(p for p in Path(a.normal_klasor).rglob("*") if p.suffix.lower() in (".wav", ".csv"))
    if len(dosyalar) < 5:
        sys.exit("En az ~5 normal kayıt gerekli.")
    c = Path(a.cikti); c.mkdir(parents=True, exist_ok=True)
    print("AE esik:", ae_egit(dosyalar, c / "ae", epoch=a.epoch, batch_onnx=a.batch_onnx, csv_sr=a.csv_sr))
    # Kalibrasyon ile canlı izleme AYNI embedding yöntemini kullanmalı: kartta C7x (TIDL) varsa onunla, yoksa CPU ile.
    import os
    from yamnet_govde import GovdeGomucu
    tidl_dir = Path(a.yamnet_onnx).parent / "tidl"
    gom, govde = None, "cpu"
    if os.environ.get("SES_TIDL", "auto") != "0" and (tidl_dir / "artifacts").is_dir():
        try:
            import onnxruntime as _ort
            var = "TIDLExecutionProvider" in _ort.get_available_providers()
        except Exception:  # noqa: BLE001
            var = False
        if var:
            g = GovdeGomucu(tidl_dir / "yamnet_govde_si.onnx", "CPUExecutionProvider", tidl_dir / "artifacts")
            if g.tidl:
                gom, govde = g, "tidl"
    if gom is None:
        gom = Gomucu(a.yamnet_onnx)
    print("embedding yontemi:", govde)
    m = egit_emb(dosyalar, gom, "knn", csv_sr=a.csv_sr)
    m.govde = govde
    m.kaydet(c / "emb"); shutil.copy(a.yamnet_onnx, c / "emb" / "yamnet.onnx")
    tidl = Path(a.yamnet_onnx).parent / "tidl"     # C7x (TIDL) derlemesi varsa kalibre modele de taşı
    if tidl.is_dir():
        shutil.copytree(tidl, c / "emb" / "tidl", dirs_exist_ok=True)
    (c / "birlesik.json").write_text(json.dumps({"kural": a.kural, "kademe_alt": 0.5, "kademe_ust": 2.0}))
    print("birlesik model yazildi:", c)


if __name__ == "__main__":
    main()
