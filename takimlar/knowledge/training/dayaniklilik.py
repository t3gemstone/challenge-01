"""Dayanıklılık analizi: model gerçek ortam koşullarında (hoparlör, yankı, uzaklık, düşük ses, fan açıkken)
drone'u ne kadar yakalıyor, drone olmayan seslerde yanlış alarm artıyor mu? (koşullar: kosullar.py)

Pencere düzeyinde (0,5 s, eşik 0,5) ölçer; ONNX modeli CPU'da çalışır (veri seti gerektirmez, laptop'ta çalışır).

Kaynaklar (en az biri drone, en az biri negatif):
  --drone-parquet   DADS parquet dosyaları (drone-*.wav satırları)       --drone-wav   WAV klasörü
  --esc             ESC-50 kök klasörü (fold 5 negatif, süpürge/çamaşır makinesi karışım gürültüsü)
  --negatif-wav     WAV klasörü                                          --gurultu-wav karışım için WAV klasörü
  (hiçbiri verilmezse: kendi kalibrasyon kayıtlarımız, oturumlar.csv)

Kullanım:
  python training/dayaniklilik.py --drone-parquet <dads>/train-00038-of-00039.parquet --esc <ESC-50-master>
  python training/dayaniklilik.py --model yeni.onnx --etiket yeni      # iki modeli karşılaştırmak için
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import kosullar as k  # noqa: E402
from cikarim import VARSAYILAN_MODEL, DroneModeli, pencereler  # noqa: E402
from hazirla import oku as wav_oku  # noqa: E402  (eğitimle aynı süzgeçli yeniden örnekleme; ESC-50 44,1 kHz)

N = 8000


class TorchModeli:
    """Eğitim kontrol noktası (.pt) ile doğrudan (ONNX'e aktarmadan) ölçmek için; aynı log-mel (src/ozellik.py)."""

    def __init__(self, yol: Path):
        import torch
        from egit import model_kur
        import ozellik
        self.torch, self.oz = torch, ozellik
        ck = torch.load(yol, map_location="cpu", weights_only=True)
        self.m = model_kur(ck["model_adi"])
        self.m.load_state_dict(ck["agirliklar"])
        self.m.eval()

    def olasilik(self, x):
        with self.torch.no_grad():
            logit, _ = self.m(self.torch.from_numpy(self.oz.log_mel(x)[None, None]))
        return float(self.torch.softmax(logit.reshape(1, -1), 1)[0, 1])


def _pencereler(x, en_fazla):
    out = [p for p in pencereler(x) if np.abs(p).max() > 1e-3]
    return out[:en_fazla]


def parquet_drone(yollar, n, rng):
    import pyarrow.parquet as pq
    import wave
    out = []
    for yol in yollar:
        for g in pq.ParquetFile(yol).iter_batches(batch_size=512, columns=["audio"]):
            ad, bayt = g.column(0).field("path").to_pylist(), g.column(0).field("bytes")
            for i, a in enumerate(ad):
                if a.startswith("drone"):
                    with wave.open(io.BytesIO(bayt[i].as_py())) as w:
                        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
                        if w.getframerate() != 16000:
                            continue
                    out += _pencereler(x, 1)
    rng.shuffle(out)
    return out[:n]


def wav_klasoru(kok, n, rng, pencere_basina=4):
    out = []
    for yol in sorted(Path(kok).rglob("*.wav")):
        out += _pencereler(wav_oku(yol), pencere_basina)
    rng.shuffle(out)
    return out[:n]


def esc_negatif(kok, n, rng):
    kok = Path(kok)
    satirlar = list(csv.DictReader(open(kok / "meta" / "esc50.csv")))
    negatif, gurultu, sinif = [], [], []
    for s in satirlar:
        if s["fold"] != "5":
            continue
        ps = _pencereler(wav_oku(kok / "audio" / s["filename"]), 10)
        negatif += ps
        sinif += [s["category"]] * len(ps)
        if s["category"] in ("vacuum_cleaner", "washing_machine", "engine"):
            gurultu.append(wav_oku(kok / "audio" / s["filename"]))
    sira = rng.permutation(len(negatif))[:n]
    return [negatif[i] for i in sira], [sinif[i] for i in sira], gurultu


def kayit_kaynaklari(n, rng):
    from kayitlar import kayitlari_listele
    kal = [x for x in kayitlari_listele() if x.kullanim == "kalibrasyon"]
    poz = [p for x in kal if x.pozitif for p in _pencereler(wav_oku(x.yol), 10 ** 6)]
    neg = [(p, x.sinif) for x in kal if not x.pozitif for p in _pencereler(wav_oku(x.yol), 10 ** 6)]
    gur = [wav_oku(x.yol) for x in kal if x.sinif in ("fan", "fon", "supurge", "klima")]
    rng.shuffle(poz)
    rng.shuffle(neg)
    return poz[:n], [p for p, _ in neg[:n]], [s for _, s in neg[:n]], gur


def kosul_listesi(gurultuler):
    def karisim(snr):
        def f(x, rng):
            g = gurultuler[rng.integers(len(gurultuler))]
            bas = rng.integers(0, max(1, len(g) - N))
            return k.karistir(x, np.resize(g[bas:bas + N], N), snr)
        return f
    L = [
        ("temiz (-12 dBFS)", lambda x, r: k.seviye(x, -12)),
        ("sessiz -30 dBFS", lambda x, r: k.seviye(x, -30)),
        ("sessiz -40 dBFS", lambda x, r: k.seviye(x, -40)),
        ("sessiz -50 dBFS", lambda x, r: k.seviye(x, -50)),
        ("telefon hoparlörü", lambda x, r: k.seviye(k.hoparlor(x, 300, 6000, 0.3), -12)),
        ("bluetooth hoparlör", lambda x, r: k.seviye(k.hoparlor(x, 120, 8000, 0.1), -12)),
        ("yankı RT60 0,3 s", lambda x, r: k.seviye(k.yanki(x, 0.3, r), -12)),
        ("yankı RT60 0,8 s", lambda x, r: k.seviye(k.yanki(x, 0.8, r, drr_db=-3), -12)),
        ("uzak 5 m", lambda x, r: k.mesafe(x, 5, r)),
        ("uzak 15 m", lambda x, r: k.mesafe(x, 15, r)),
        ("uzak 30 m", lambda x, r: k.mesafe(x, 30, r)),
        ("telefon + yankı 0,5 s (demo)", lambda x, r: k.seviye(k.yanki(k.hoparlor(x, 300, 6000, 0.3), 0.5, r), -15)),
    ]
    if gurultuler:
        L += [(f"makine sesiyle karışık SNR {s:+d} dB", karisim(s)) for s in (10, 0, -5)]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=VARSAYILAN_MODEL)
    ap.add_argument("--drone-parquet", nargs="*", default=[])
    ap.add_argument("--drone-wav", type=Path)
    ap.add_argument("--drone-npy", type=Path, help="(n, 8000) int16 drone parçaları")
    ap.add_argument("--dads-dogrulama", action="store_true",
                    help="B bilgisayarında: hazir/dads_drone.npy'nin doğrulama ayrımı (eğitimde görülmeyen drone)")
    ap.add_argument("--esc", type=Path)
    ap.add_argument("--negatif-wav", type=Path)
    ap.add_argument("--gurultu-wav", type=Path)
    ap.add_argument("--n", type=int, default=500, help="koşul başına pencere sayısı (drone ve negatif ayrı)")
    ap.add_argument("--esik", type=float, default=0.5)
    ap.add_argument("--cikti", type=Path, default=None)
    ap.add_argument("--etiket", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    neg_sinif, gurultuler = [], []
    if a.drone_parquet or a.drone_wav or a.drone_npy or a.dads_dogrulama or a.esc or a.negatif_wav:
        if a.dads_dogrulama:
            from egit import HAZIR, dogrulama_mi
            dn = np.load(HAZIR / "dads_drone.npy", mmap_mode="r")
            idx = np.flatnonzero(dogrulama_mi(np.load(HAZIR / "dads_drone_no.npy"), "drone"))
            drone = [dn[i].astype(np.float32) / 32768 for i in np.sort(rng.choice(idx, min(a.n, len(idx)), replace=False))]
        elif a.drone_npy is not None:
            dn = np.load(a.drone_npy)
            drone = [dn[i].astype(np.float32) / 32768 for i in rng.permutation(len(dn))[:a.n]]
        elif a.drone_parquet:
            drone = parquet_drone(a.drone_parquet, a.n, rng)
        else:
            drone = wav_klasoru(a.drone_wav, a.n, rng)
        if a.esc:
            negatif, neg_sinif, gurultuler = esc_negatif(a.esc, a.n, rng)
        else:
            negatif = wav_klasoru(a.negatif_wav, a.n, rng)
            neg_sinif = ["negatif"] * len(negatif)
    else:
        drone, negatif, neg_sinif, gurultuler = kayit_kaynaklari(a.n, rng)
    if a.gurultu_wav:
        gurultuler = [wav_oku(p) for p in sorted(a.gurultu_wav.rglob("*.wav"))]
    print(f"drone {len(drone)} pencere, negatif {len(negatif)} pencere, karışım gürültüsü {len(gurultuler)} kayıt")

    model = TorchModeli(a.model) if a.model.suffix == ".pt" else DroneModeli(a.model, cpu=True)
    sonuclar = []
    for ad, f in kosul_listesi(gurultuler):
        r = np.random.default_rng(1)
        p_d = np.array([model.olasilik(f(x, r)) for x in drone])
        satir = {"kosul": ad, "yakalama": float((p_d > a.esik).mean()), "ort_olasilik": float(p_d.mean())}
        if not ad.startswith(("makine", "uzak")) and negatif:  # negatiflere de aynı koşul: yanlış alarm artıyor mu?
            r = np.random.default_rng(2)
            p_n = np.array([model.olasilik(f(x, r)) for x in negatif])
            satir["yanlis_alarm"] = float((p_n > a.esik).mean())
            yanlis = [neg_sinif[i] for i in np.flatnonzero(p_n > a.esik)]
            satir["en_cok_yanlis_alarm"] = {s: yanlis.count(s) for s in sorted(set(yanlis), key=yanlis.count, reverse=True)[:3]}
        sonuclar.append(satir)
        far = f"{100 * satir['yanlis_alarm']:5.1f}%" if "yanlis_alarm" in satir else "    -"
        print(f"  {ad:<34} drone yakalama {100 * satir['yakalama']:5.1f}%  (ort p {satir['ort_olasilik']:.2f})  "
              f"yanlış alarm {far}  {satir.get('en_cok_yanlis_alarm', '')}", flush=True)

    cikti = a.cikti or (Path(__file__).resolve().parents[3].parent / "data" / "dayaniklilik")
    cikti.mkdir(parents=True, exist_ok=True)
    ek = f"_{a.etiket}" if a.etiket else ""
    (cikti / f"dayaniklilik{ek}.json").write_text(json.dumps({"model": a.model.name, "esik": a.esik, "sonuclar": sonuclar},
                                                            ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 0.35 * len(sonuclar) + 1.2))
        y = np.arange(len(sonuclar))[::-1]
        ax.barh(y, [100 * s["yakalama"] for s in sonuclar], color="#2f6fb0")
        ax.set_yticks(y, [s["kosul"] for s in sonuclar], fontsize=8)
        ax.set_xlabel("Drone yakalama oranı (%), 0,5 s pencere")
        ax.set_xlim(0, 100)
        ax.grid(axis="x", alpha=0.3)
        ax.set_title(f"Dayanıklılık: {a.model.name}{' ' + a.etiket if a.etiket else ''}")
        fig.tight_layout()
        fig.savefig(cikti / f"dayaniklilik{ek}.png", dpi=150)
    except ImportError:
        pass
    print(f"Sonuçlar: {cikti}")


if __name__ == "__main__":
    main()
