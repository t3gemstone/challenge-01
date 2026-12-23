"""Gürültülü kalibrasyon testi: kalibrasyon klipleri, kalibrasyon bölümündeki gürültü kayıtlarıyla karıştırılır.
Karışımlar tohumla belirlenir ve diske yazılmaz. Test paketi kullanılmaz.

Koşullar (havuz başına):
  drone_snr+5 / +0 / -5 : her drone klibi + gürültü; SNR klibin sesli bölümlerinin RMS'ine göre
  yok_0                 : her drone-yok klibi + gürültü (0 dB)
  saf                   : 100 adet 10 s'lik gürültü kesiti, kayıttaki düzeyiyle

  python training/gurultu_karisim.py olc <onnx> <ad> <havuz_adi> "<wav_deseni>" --kal <kal_dizini> --cikti <dizin>
  python training/gurultu_karisim.py ozet <dizin> <ad>:<esik>[:<ortalama_sn>] ...

19 Aralık'ta kullanılan havuzlar: mavd = MAVD Rivera kalibrasyon kayıtları (3 dosya), sonyc = SONYC-UST v2.3
validate bölümünden insan sesi etiketi olmayan ve konuşma taraması 0,3'ün altında kalan 243 kayıt.
"""
import argparse
import csv
import glob
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cikarim import DroneModeli, klip_alarmi, pencereler  # noqa: E402

N = 160000
SNRLER = (5, 0, -5)


def oku(p):
    sr, x = wavfile.read(str(p))
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
    if x.ndim > 1:
        x = x.mean(1)
    return resample_poly(x, 16000, sr).astype(np.float32) if sr != 16000 else x


def aktif_rms(x):
    f = x[: len(x) // 8000 * 8000].reshape(-1, 8000)
    r = np.sqrt((f ** 2).mean(1))
    return float(np.sqrt((r[r >= np.percentile(r, 30)] ** 2).mean()) + 1e-9)


def tohum(*p):
    return int.from_bytes(hashlib.sha256("|".join(map(str, p)).encode()).digest()[:8], "little")


def olc(a):
    gur = [g for g in (oku(p) for p in sorted(glob.glob(a.desen))) if len(g) >= N]
    if not gur:
        raise SystemExit("gürültü havuzu boş")

    def kesit(*anahtar):
        r = np.random.default_rng(tohum(a.havuz, *anahtar))
        g = gur[r.integers(len(gur))]
        o = r.integers(len(g) - N + 1)
        return g[o:o + N]

    def karistir(x, g, snr):
        y = x + g[: len(x)] * aktif_rms(x) / aktif_rms(g[: len(x)]) / 10 ** (snr / 20)
        return y / max(1.0, float(np.abs(y).max()))

    rs = list(csv.DictReader(open(a.kal / "kalibrasyon.csv", encoding="utf-8")))
    m = DroneModeli(model_yolu=a.onnx, artifacts=None, cpu=True)
    prob = lambda x: np.array([m.olasilik(w) for w in pencereler(x)], dtype=np.float32)  # noqa: E731
    klipler = [(r["sinif"] == "drone", oku(a.kal / "ornekler" / r["dosya"])) for r in rs]
    sonuc = {f"drone_snr{s:+d}": np.stack([prob(karistir(x, kesit("d", i, s), s))
                                            for i, (d, x) in enumerate(klipler) if d]) for s in SNRLER}
    sonuc["yok_0"] = np.stack([prob(karistir(x, kesit("y", i), 0)) for i, (d, x) in enumerate(klipler) if not d])
    sonuc["saf"] = np.stack([prob(kesit("s", i)) for i in range(100)])
    a.cikti.mkdir(parents=True, exist_ok=True)
    np.savez(a.cikti / f"{a.ad}_{a.havuz}.npz", **sonuc)
    print(a.ad, a.havuz, {k: v.shape for k, v in sonuc.items()}, flush=True)


def ozet(a):
    print(f"{'model':22s} {'havuz':6s} {'+5':>6s} {'0':>6s} {'-5':>6s} {'ort(0,-5)':>9s} {'yok+g':>8s} {'saf':>6s}")
    for arg in a.modeller:
        p = arg.split(":")
        ad, esik, sn = p[0], float(p[1]), float(p[2]) if len(p) > 2 else 2.0
        for f in sorted(a.dizin.glob(f"{ad}_*.npz")):
            z = np.load(f)
            al = {k: np.array([klip_alarmi(list(x), esik, sn)[0] for x in z[k]]) for k in z.files}
            r = {s: al[f"drone_snr{s:+d}"].mean() for s in SNRLER}
            print(f"{ad:22s} {f.stem[len(ad) + 1:]:6s} {r[5]:6.1%} {r[0]:6.1%} {r[-5]:6.1%} {(r[0] + r[-5]) / 2:9.1%} "
                  f"{int(al['yok_0'].sum()):3d}/{len(al['yok_0'])} {int(al['saf'].sum()):2d}/{len(al['saf'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = ap.add_subparsers(dest="komut", required=True)
    o = alt.add_parser("olc")
    o.add_argument("onnx")
    o.add_argument("ad")
    o.add_argument("havuz")
    o.add_argument("desen", help="gürültü WAV'ları için glob deseni (tırnak içinde)")
    o.add_argument("--kal", type=Path, required=True)
    o.add_argument("--cikti", type=Path, required=True)
    z = alt.add_parser("ozet")
    z.add_argument("dizin", type=Path)
    z.add_argument("modeller", nargs="+")
    a = ap.parse_args()
    olc(a) if a.komut == "olc" else ozet(a)


if __name__ == "__main__":
    main()
