"""Dış (eğitimde hiç görülmemiş) açık veri setlerinde model ölçümü: modelin gerçekten genelleyip genellemediği.

Neden: DADS doğrulamasında F1 0,99 olan model, başka mikrofon ve ortamda kaydedilmiş drone seslerinde çöküyor
(15 Ara ölçümü, repodaki ONNX: ITU ARIS %1, Svanström %53 klip yakalama). Model seçimi bu tabloya göre yapılır.

Kaynaklar (hepsi isteğe bağlı; verilenler ölçülür). İndirme: training/acik_veri_indir.sh
  --itu DIR      ITU ARIS Lab. Acoustic Drone Dataset (CC BY 4.0), klasörde groups.json olmalı.
                 --itu-bolum: hepsi | train | val | test (splits/split_interval_disjoint.json). ITU'nun bir kısmı
                 eğitimde kullanıldıysa yalnızca 'test' bölümü ölçülmeli.
  --svan DIR     Svanström drone detection dataset Data/Audio (CC0): DRONE_*, HELICOPTER_*, BACKGROUND_*
  --klasor AD:SINIF:DIR   herhangi bir wav klasörü (alt klasörler dahil), SINIF = drone | yok. Birden çok verilebilir.
                 Örn. Kielce NORSONIC140 kayıtları: --klasor kielce_lapalice:drone:<VERI>/acik/kielce/X6_D14_S900/NORSONIC140

Ölçülenler (kaynak başına):
  pencere   : 0,5 s pencerelerde p > 0,5 oranı
  klip      : 10 s parçalarda karar kuralı (src/cikarim.py: son 3 s ortalaması > eşik) ile alarm oranı
Drone kaynaklarında yüksek, 'yok' kaynaklarında düşük olmalı. En sonda: drone ortalama yakalama ve yok ortalama
yanlış alarm (kaynakların eşit ağırlıklı ortalaması, büyük kaynak baskın çıkmasın diye).

Kullanım:
  python training/dis_test.py --model model/drone_mn10.onnx --itu <VERI>/acik/itu --svan <VERI>/acik/svan/audio
  python training/dis_test.py --model <VERI>/egitim/temiz_mn05/en_iyi.pt ...   # .pt doğrudan (GPU varsa GPU)
  --json sonuc.json ile kaydedilir; birden çok --model verilirse yan yana tablo.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "training"))
import ozellik  # noqa: E402
from cikarim import ESIK, ORTALAMA_SN, klip_alarmi  # noqa: E402

SR = ozellik.ORNEKLEME_HIZI
PENCERE = ozellik.PENCERE_ORNEK
KLIP_PENCERE = 20  # 10 s


def wav_oku(yol) -> np.ndarray:
    sr, x = wavfile.read(str(yol))
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128) / 128
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


def pencerele(x: np.ndarray) -> np.ndarray:
    n = len(x) // PENCERE
    return x[: n * PENCERE].reshape(n, PENCERE)


# ---------------------------------------------------------------- kaynaklar: ad -> (sinif, [kayıt başına pencereler])
def itu_kaynagi(kok: Path, bolum: str):
    """Grupları (50 % örtüşmeli 1 s parçalar) birleştirip sürekli kayda çevirir; her grup bir kayıt."""
    g = json.loads((kok / "groups.json").read_text(encoding="utf-8"))
    atama = None
    if bolum != "hepsi":
        atama = json.loads((kok / "splits" / "split_interval_disjoint.json").read_text(encoding="utf-8"))["assignment"]
    gruplar = defaultdict(list)
    for s in g["segments"]:
        if atama is None or atama.get(s["file"]) == bolum:
            gruplar[s["group"]].append(s["file"])
    drone, yok = [], []
    for ad, dosyalar in sorted(gruplar.items()):
        dosyalar.sort()
        parca = [wavfile.read(str(kok / f))[1].astype(np.float32) / 32768 for f in dosyalar]
        h = len(parca[0]) // 2
        ses = [parca[0]] + [b[h:] for b in parca[1:]]  # her parçanın yeni olan ikinci yarısı
        x = wav_oku_dizi(np.concatenate(ses), 22050)
        (drone if s_drone(ad) else yok).append(pencerele(x))
    return {f"ITU ARIS ({bolum}) drone": ("drone", drone), f"ITU ARIS ({bolum}) arka plan": ("yok", yok)}


def s_drone(grup: str) -> bool:
    return grup.startswith("drone")


def wav_oku_dizi(x, sr):
    g = gcd(SR, sr)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def svan_kaynagi(kok: Path):
    out = {}
    for onek, ad, sinif in (("DRONE", "Svanström drone", "drone"), ("HELICOPTER", "Svanström helikopter", "yok"),
                            ("BACKGROUND", "Svanström arka plan", "yok")):
        out[ad] = (sinif, [pencerele(wav_oku(f)) for f in sorted(kok.glob(f"{onek}_*.wav"))])
    return out


def klasor_kaynagi(tanim: str):
    ad, sinif, yol = tanim.split(":", 2)
    assert sinif in ("drone", "yok"), tanim
    dosyalar = sorted(Path(yol).rglob("*.wav")) + sorted(Path(yol).rglob("*.WAV"))
    return {ad: (sinif, [pencerele(wav_oku(f)) for f in dosyalar])}


# ---------------------------------------------------------------- modeller
class Model:
    def __init__(self, yol: Path):
        self.ad = yol.parent.name if yol.suffix == ".pt" else yol.stem
        if yol.suffix == ".pt":
            import torch
            from egit import model_kur
            self.torch = torch
            self.cihaz = "cuda" if torch.cuda.is_available() else "cpu"
            ck = torch.load(yol, map_location="cpu", weights_only=True)
            self.m = model_kur(ck["model_adi"])
            self.m.load_state_dict(ck["agirliklar"])
            self.m.eval().to(self.cihaz)
            self.onnx = None
        else:
            import onnxruntime as ort
            self.onnx = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])

    def olasiliklar(self, pencereler: np.ndarray) -> np.ndarray:
        if len(pencereler) == 0:
            return np.zeros(0)
        mel = np.stack([ozellik.log_mel(p) for p in pencereler])[:, None].astype(np.float32)
        if self.onnx is not None:
            lo = np.concatenate([self.onnx.run(None, {"mel": m[None]})[0] for m in mel]).astype(np.float64)
        else:
            out = []
            with self.torch.no_grad():
                for i in range(0, len(mel), 256):
                    lo_, _ = self.m(self.torch.from_numpy(mel[i:i + 256]).to(self.cihaz))
                    out.append(lo_.reshape(len(mel[i:i + 256]), -1).float().cpu().numpy())
            lo = np.concatenate(out).astype(np.float64)
        e = np.exp(lo - lo.max(1, keepdims=True))
        return e[:, 1] / e.sum(1)


def olc(model: Model, kaynaklar: dict, esik: float, ortalama_sn: float) -> dict:
    sonuc = {}
    for ad, (sinif, kayitlar) in kaynaklar.items():
        pw, klip = [], []
        for pen in kayitlar:
            p = model.olasiliklar(pen)
            pw.append(p)
            for i in range(0, len(p) - KLIP_PENCERE + 1, KLIP_PENCERE):
                klip.append(klip_alarmi(p[i:i + KLIP_PENCERE], esik, ortalama_sn)[0])
            if len(p) < KLIP_PENCERE and len(p) >= int(ortalama_sn * 2):  # kısa kayıt (ör. 10 s'den kısa)
                klip.append(klip_alarmi(p, esik, ortalama_sn)[0])
        pw = np.concatenate(pw) if pw else np.zeros(0)
        sonuc[ad] = {"sinif": sinif, "pencere": int(len(pw)), "klip": len(klip),
                     "pencere_p05": float(np.mean(pw > 0.5)) if len(pw) else float("nan"),
                     "klip_alarm": float(np.mean(klip)) if klip else float("nan")}
    d = [r["klip_alarm"] for r in sonuc.values() if r["sinif"] == "drone" and r["klip"]]
    y = [r["klip_alarm"] for r in sonuc.values() if r["sinif"] == "yok" and r["klip"]]
    sonuc["_ozet"] = {"drone_yakalama_ort": float(np.mean(d)) if d else float("nan"),
                      "yanlis_alarm_ort": float(np.mean(y)) if y else float("nan")}
    return sonuc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, nargs="+", default=[KOK / "model" / "drone_mn10.onnx"])
    ap.add_argument("--itu", type=Path)
    ap.add_argument("--itu-bolum", default="hepsi", choices=["hepsi", "train", "val", "test"])
    ap.add_argument("--svan", type=Path)
    ap.add_argument("--klasor", action="append", default=[])
    ap.add_argument("--esik", type=float, default=ESIK)
    ap.add_argument("--ortalama-sn", type=float, default=ORTALAMA_SN)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    kaynaklar = {}
    if a.itu:
        kaynaklar.update(itu_kaynagi(a.itu, a.itu_bolum))
    if a.svan:
        kaynaklar.update(svan_kaynagi(a.svan))
    for t in a.klasor:
        kaynaklar.update(klasor_kaynagi(t))
    if not kaynaklar:
        ap.error("en az bir kaynak verin (--itu, --svan, --klasor)")
    for ad, (sinif, k) in kaynaklar.items():
        print(f"  {ad}: {sinif}, {len(k)} kayıt, {sum(len(x) for x in k) / 2 / 60:.1f} dk", flush=True)

    tum = {}
    for yol in a.model:
        m = Model(yol)
        tum[m.ad] = olc(m, kaynaklar, a.esik, a.ortalama_sn)
        print(f"  ölçüldü: {m.ad}", flush=True)

    adlar = list(tum)
    print(f"\nKlip (10 s) alarm oranı, karar kuralı: son {a.ortalama_sn:g} s ortalaması > {a.esik:g}  "
          f"[parantezde: pencere p>0,5]\n")
    print("| Kaynak | Sınıf | Klip | " + " | ".join(adlar) + " |")
    print("|---|---|---|" + "---|" * len(adlar))
    for ad, (sinif, _) in kaynaklar.items():
        r0 = tum[adlar[0]][ad]
        hucre = [f"%{100 * tum[m][ad]['klip_alarm']:.0f} ({100 * tum[m][ad]['pencere_p05']:.0f})" for m in adlar]
        print(f"| {ad} | {sinif} | {r0['klip']} | " + " | ".join(hucre) + " |")
    print("| **drone yakalama (kaynak ort.)** | | | " +
          " | ".join(f"**%{100 * tum[m]['_ozet']['drone_yakalama_ort']:.0f}**" for m in adlar) + " |")
    print("| **yanlış alarm (kaynak ort.)** | | | " +
          " | ".join(f"**%{100 * tum[m]['_ozet']['yanlis_alarm_ort']:.1f}**" for m in adlar) + " |")
    if a.json:
        a.json.write_text(json.dumps(tum, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nKaydedildi: {a.json}")


if __name__ == "__main__":
    main()
