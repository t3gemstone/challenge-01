"""TIDL 8-bit nicemleme (quantization) için kalibrasyon girdileri hazırlar.

TIDL derleyicisi aktivasyon aralıklarını bu örneklerden ölçer; örnekler kartta göreceğimiz sesleri temsil
etmelidir. Eğitim havuzundan (test seti DEĞİL) karışık bir küme seçilir: drone, drone olmayan ortam sesleri,
ESC-50 ve gürültü. Çıktı: VERI_DIZINI/tidl/kalibrasyon.npy  (N, 1, 128, 51) float32 log-mel.

Kullanım (ana makinede, eğitim ortamında):
  python derleme/kalibrasyon_hazirla.py [--n 64]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

KLASOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KLASOR / "src"))
from ozellik import log_mel  # noqa: E402

REPO_KOKU = KLASOR.parents[1]
VERI = Path(os.environ.get("VERI_DIZINI", REPO_KOKU.parent / "data"))
HAZIR = VERI / "hazir"

# kaynak dosyası -> kalibrasyon kümesindeki pay
PAYLAR = {"dads_drone": 0.4, "dads_bos": 0.25, "esc50": 0.2, "musan": 0.1, "ruzgar": 0.05}


def agirlik(ad: str, n: int):
    """Seçim olasılıkları: DADS'ta lisansı uygun olmayan Al-Emadi klipleri (no 1-1332) alınmaz; kayıtlarda her
    oturum kaynağı (itu, kie ...) ve sınıf eşit pay alır. Diğerlerinde None (düzgün dağılım)."""
    if ad == "dads_drone":
        w = (np.load(HAZIR / "dads_drone_no.npy") > 1332).astype(float)
    elif ad == "kayit":
        m = np.load(HAZIR / "kayit_meta.npz")
        kaynak = np.array([o.split("-")[0] for o in m["oturum_adlari"]])[m["oturum"]]
        _, ters, say = np.unique(kaynak, return_inverse=True, return_counts=True)
        w = 1.0 / say[ters]
    else:
        return None
    assert len(w) == n
    return w / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--ad", default="kalibrasyon", help="ör. kontrol --tohum 1: derleme sonrası bağımsız kontrol kümesi")
    ap.add_argument("--izinli", help="Yalnız onaylı eğitim oturumları")
    a = ap.parse_args()
    rng = np.random.default_rng(a.tohum)
    if a.izinli:
        sys.path.insert(0, str(KLASOR / "training"))
        from izinli import yukle
        x, kal, poz, _, _, veri_id = yukle(a.izinli)
        if a.n < 2 or a.n > (~kal).sum():
            ap.error("--n en az 2 ve en fazla eğitim penceresi sayısı olmalı")
        gruplar = [np.flatnonzero(~kal & (poz == etiket)) for etiket in (True, False)]
        ilk = min(len(gruplar[0]), max(a.n // 2, a.n - len(gruplar[1])))
        secim = np.concatenate([rng.choice(g, n, replace=False)
                                for g, n in zip(gruplar, (ilk, a.n - ilk))])
        ornekler = [log_mel(x[i].astype(np.float32) / 32768.0) for i in secim]
        print(f"İzinli eğitim paketi {veri_id}, pozitif {ilk}, negatif {a.n - ilk}")
    else:
        paylar = dict(PAYLAR)
        # Varsa ev aletleri (Freesound) ve kendi mikrofon kayıtlarımız (oturumlar.csv: egitim+kalibrasyon; test YOK)
        # da eklenir: nicemleme aralıkları kartta duyacağımız seslere göre ölçülsün.
        for ad, pay in (("freesound", 0.10), ("kayit", 0.20)):
            if (HAZIR / f"{ad}.npy").exists():
                paylar = {k: v * (1 - pay) for k, v in paylar.items()} | {ad: pay}
        ornekler = []
        for ad, pay in paylar.items():
            x = np.load(HAZIR / f"{ad}.npy", mmap_mode="r")
            k = max(1, round(a.n * pay))
            for i in np.sort(rng.choice(len(x), k, replace=False, p=agirlik(ad, len(x)))):
                ornekler.append(log_mel(x[i].astype(np.float32) / 32768.0))
            print(f"{ad}: {k} örnek")
    m = np.stack(ornekler)[:, None].astype(np.float32)
    rng.shuffle(m)
    hedef = VERI / "tidl" / f"{a.ad}.npy"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    np.save(hedef, m)
    print(f"{hedef}: {m.shape}, aralık [{m.min():.2f}, {m.max():.2f}]")


if __name__ == "__main__":
    main()
