"""Birleşik modeli (autoencoder + YAMNet-kNN) temiz + hafif gürültü karışımlı NORMAL kayıtlarla eğitir.

Her normal klibin yanına, verilen SNR değerlerinde (varsayılan 12 ve 6 dB) gürültü karıştırılmış kopyalar eklenir.
Gürültü kayıtları yalnız normal kliplerin üstüne karıştırılır; arıza sesi kullanılmaz.
Eşik/doğrulama ayrımı KAYNAK KLİP bazındadır: bir klibin temiz ve gürültülü kopyaları hep aynı tarafta kalır
(yoksa eğitimde görülmüş sesin kopyasıyla eşik hesaplanırdı).

  python3 training/egit_gurultulu.py --normal-klasor veri/egitim/normal --gurultu-klasor gurultu \
      --yamnet-onnx model/emb/yamnet.onnx --cikti model_yeni [--snr 12 6] [--gurultu-dosyalar big_70.wav small_60.wav]
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from egit_birlesik import ae_egit            # noqa: E402
from egit_yamnet import egit as egit_emb      # noqa: E402
from ozellik import ses_yukle                 # noqa: E402


def yaz(p, x):
    x = np.clip(np.asarray(x) * 32768.0, -32768, 32767).astype(np.int16)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal-klasor", nargs="+", required=True, help="yalnızca sağlam makine kayıtları (bir ya da birkaç klasör)")
    ap.add_argument("--gurultu-klasor", required=True, help="ortam/fabrika gürültüsü .wav kayıtları (16 kHz)")
    ap.add_argument("--gurultu-dosyalar", nargs="*", default=None, help="kullanılacak gürültü dosya adları (varsayılan: hepsi)")
    ap.add_argument("--snr", nargs="*", type=float, default=[12.0, 6.0])
    ap.add_argument("--yamnet-onnx", required=True)
    ap.add_argument("--cikti", default="model")
    ap.add_argument("--kural", choices=["max", "ortalama"], default="max")
    ap.add_argument("--batch-onnx", type=int, default=None)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--kopya-klasor", default=None, help="gürültülü kopyaların yazılacağı geçici klasör")
    a = ap.parse_args()

    rng = np.random.default_rng(a.tohum)
    gk = Path(a.gurultu_klasor)
    adlar = a.gurultu_dosyalar or sorted(p.name for p in gk.glob("*.wav"))
    gur = [ses_yukle(gk / ad) for ad in adlar]
    print("gurultu dosyalari:", adlar, "| SNR:", a.snr, flush=True)

    kaynak = sorted(p for k in a.normal_klasor for p in Path(k).rglob("*.wav"))
    if len(kaynak) < 10:
        sys.exit("En az ~10 normal kayıt gerekli.")
    idx = rng.permutation(len(kaynak))
    nv = max(2, int(len(kaynak) * 0.2))
    dogr_kaynak = {int(i) for i in idx[:nv]}

    tmp = Path(a.kopya_klasor or tempfile.mkdtemp(prefix="gurultulu_"))
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    egt, dogr = [], []
    for i, p in enumerate(kaynak):
        x = ses_yukle(p)
        hedef = dogr if i in dogr_kaynak else egt
        hedef.append(p)                                   # temiz klibin kendisi
        for snr in a.snr:
            g = gur[rng.integers(0, len(gur))]
            b = rng.integers(0, max(1, len(g) - len(x)))
            gg = g[b:b + len(x)]
            if len(gg) < len(x):
                gg = np.resize(gg, len(x))
            y = x + gg * np.sqrt((np.mean(x ** 2) + 1e-12) / (np.mean(gg ** 2) + 1e-12) / 10 ** (snr / 10))
            q = tmp / f"{i:04d}_g{int(snr)}_{p.name}"
            yaz(q, y); hedef.append(q)
    print(f"kaynak klip {len(kaynak)} -> egitim dosyasi {len(egt)}, dogrulama dosyasi {len(dogr)}", flush=True)

    c = Path(a.cikti); c.mkdir(parents=True, exist_ok=True)
    print("AE esik:", ae_egit(egt + dogr, c / "ae", batch_onnx=a.batch_onnx, bolme=(egt, dogr)), flush=True)

    # Kalibrasyon/canlı izleme ile AYNI embedding yöntemi (kartta C7x/TIDL varsa o), yoksa CPU
    from yamnet import Gomucu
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
    print("embedding yontemi:", govde, flush=True)
    m = egit_emb(egt + dogr, gom, "knn", bolme=(egt, dogr))
    m.govde = govde
    m.kaydet(c / "emb"); shutil.copy(a.yamnet_onnx, c / "emb" / "yamnet.onnx")
    if tidl_dir.is_dir():
        shutil.copytree(tidl_dir, c / "emb" / "tidl", dirs_exist_ok=True)
    (c / "birlesik.json").write_text(json.dumps({"kural": a.kural, "kademe_alt": 0.5, "kademe_ust": 2.0}))
    (c / "egitim_bilgisi.json").write_text(json.dumps({
        "kaynak_klip": len(kaynak), "snr_db": a.snr, "gurultu_dosyalar": adlar, "tohum": a.tohum,
        "egitim_dosyasi": len(egt), "dogrulama_dosyasi": len(dogr)}, indent=1))
    if a.kopya_klasor is None:
        shutil.rmtree(tmp, ignore_errors=True)
    print("birlesik model yazildi:", c)


if __name__ == "__main__":
    main()
