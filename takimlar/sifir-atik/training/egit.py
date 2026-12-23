"""Omurga ozellikleri uzerinde softmax regresyonu (CPU tarafindaki siniflandirici) egitir.

  python3 training/egit.py            # training/ozellikler.npz -> model/siniflandirici.npz

Yalnizca numpy kullanir; kartta da bilgisayarda da calisir, sonuc tekrarlanabilirdir (sabit tohum).
Adimlar:
  1) Ozellikler standartlastirilir (ortalama/sapma egitim verisinden).
  2) L2 duzenlilestirme katsayisi gruplu 5 katli capraz dogrulama ile secilir
     (ayni fotograftan turetilen artirilmis ornekler hep ayni katta kalir).
  3) Secilen katsayiyla tum veri uzerinde son model egitilir; rapor training/egitim_raporu.json'a yazilir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent.parent
TOHUM = 42


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def egit(X, y, sinif_sayisi, l2, adim=300, ogrenme=0.05):
    """Tam yigin Adam ile agirlikli (sinif dengeli) softmax regresyonu."""
    n, d = X.shape
    rng = np.random.default_rng(TOHUM)
    W = rng.normal(0, 0.01, (d, sinif_sayisi)).astype(np.float32)
    b = np.zeros(sinif_sayisi, np.float32)
    Y = np.eye(sinif_sayisi, dtype=np.float32)[y]
    sayim = np.bincount(y, minlength=sinif_sayisi).astype(np.float64)
    agirlik = (n / (sinif_sayisi * np.maximum(sayim, 1)))[y][:, None].astype(np.float32)
    mW = vW = np.zeros_like(W)
    mb = vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, adim + 1):
        P = softmax(X @ W + b)
        G = (P - Y) * agirlik / n
        gW = X.T @ G + l2 * W
        gb = G.sum(axis=0)
        mW = b1 * mW + (1 - b1) * gW
        vW = b2 * vW + (1 - b2) * gW ** 2
        mb = b1 * mb + (1 - b1) * gb
        vb = b2 * vb + (1 - b2) * gb ** 2
        W -= ogrenme * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= ogrenme * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    return W, b


def metrikler(y_gercek, y_tahmin, sinif_sayisi):
    km = np.zeros((sinif_sayisi, sinif_sayisi), np.int64)
    for g, t in zip(y_gercek, y_tahmin):
        km[g, t] += 1
    f1 = []
    for c in range(sinif_sayisi):
        tp = km[c, c]
        kesinlik = tp / km[:, c].sum() if km[:, c].sum() else 0.0
        duyarlilik = tp / km[c, :].sum() if km[c, :].sum() else 0.0
        f1.append(2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if (kesinlik + duyarlilik) else 0.0)
    mevcut = [c for c in range(sinif_sayisi) if km[c, :].sum() > 0]
    macro = float(np.mean([f1[c] for c in mevcut])) if mevcut else 0.0
    dogruluk = float(np.trace(km) / max(1, km.sum()))
    return macro, dogruluk, f1, km


def gruplu_katlar(y, grup, k=5):
    """Sinif dengeli, grup bazli k kat (ayni fotografin varyantlari ayni katta)."""
    rng = np.random.default_rng(TOHUM)
    kat_no = np.zeros(len(y), np.int64)
    for c in np.unique(y):
        gruplar = np.unique(grup[y == c])
        rng.shuffle(gruplar)
        for i, g in enumerate(gruplar):
            kat_no[grup == g] = i % k
    return kat_no


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--ozellik", default=str(KOK / "training" / "ozellikler.npz"))
    a.add_argument("--cikti", default=str(KOK / "model" / "siniflandirici.npz"))
    a.add_argument("--rapor", default=str(KOK / "training" / "egitim_raporu.json"))
    args = a.parse_args()

    if not Path(args.ozellik).is_file():
        sys.exit(f"{args.ozellik} yok. Once training/ozellik_cikar.py calistirin.")
    v = np.load(args.ozellik, allow_pickle=False)
    X = v["X"].astype(np.float32)
    y = v["y"].astype(np.int64)
    grup = v["grup"] if "grup" in v.files else np.arange(len(y))
    siniflar = [str(s) for s in v["siniflar"]]
    K = len(siniflar)
    print(f"{X.shape[0]} ornek, {X.shape[1]} ozellik, {K} sinif: {siniflar}")

    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Xs = ((X - mu) / sd).astype(np.float32)

    kat = gruplu_katlar(y, grup, k=5)
    adaylar = [1e-4, 1e-3, 1e-2, 3e-2, 1e-1]
    sonuc = {}
    for l2 in adaylar:
        tahmin = np.zeros_like(y)
        for k in range(5):
            egitim, dogrulama = kat != k, kat == k
            if dogrulama.sum() == 0:
                continue
            W, b = egit(Xs[egitim], y[egitim], K, l2)
            tahmin[dogrulama] = np.argmax(Xs[dogrulama] @ W + b, axis=1)
        macro, dogruluk, _, _ = metrikler(y, tahmin, K)
        sonuc[l2] = (macro, dogruluk)
        print(f"  L2={l2:<7g}  capraz dogrulama macro-F1={macro:.4f}  dogruluk={dogruluk:.4f}")
    en_iyi = max(adaylar, key=lambda l: (sonuc[l][0], -l))
    print(f"Secilen L2 = {en_iyi}")

    W, b = egit(Xs, y, K, en_iyi)
    egitim_macro, egitim_dogruluk, f1, km = metrikler(y, np.argmax(Xs @ W + b, axis=1), K)

    Path(args.cikti).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.cikti, W=W.astype(np.float32), b=b.astype(np.float32),
        mu=mu.astype(np.float32), sd=sd.astype(np.float32), siniflar=np.array(siniflar),
        on_isleme=v["on_isleme"] if "on_isleme" in v.files else np.array("auto"),
        omurga_adi=v["omurga_adi"] if "omurga_adi" in v.files else np.array("?"),
        l2=np.array(en_iyi),
    )
    rapor = {
        "ornek_sayisi": int(X.shape[0]),
        "ozgun_fotograf_sayisi": int(len(np.unique(grup))),
        "siniflar": siniflar,
        "sinif_basina_ornek": {s: int((y == i).sum()) for i, s in enumerate(siniflar)},
        "on_isleme": str(v["on_isleme"]) if "on_isleme" in v.files else "auto",
        "ozellik_cikarim_saglayici": str(v["saglayici"]) if "saglayici" in v.files else "?",
        "capraz_dogrulama": {str(l): {"macro_f1": round(m, 4), "dogruluk": round(d, 4)} for l, (m, d) in sonuc.items()},
        "secilen_l2": en_iyi,
        "egitim_seti_macro_f1": round(egitim_macro, 4),
        "egitim_seti_dogruluk": round(egitim_dogruluk, 4),
        "tohum": TOHUM,
    }
    Path(args.rapor).write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Tamam: {args.cikti}  (capraz dogrulama macro-F1={sonuc[en_iyi][0]:.4f}); rapor: {args.rapor}")


if __name__ == "__main__":
    main()
