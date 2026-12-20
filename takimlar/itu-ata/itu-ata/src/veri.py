"""
Kayit (CSV) temizleme, ozellik + etiket uretme ve olay bazli metrikler.
Egitim (training/egit.py) ve degerlendirme (src/degerlendir.py) ayni kodu kullanir.
Yalnizca Python standart kutuphanesi + numpy.
"""
import csv, math, os
import numpy as np
from kayip_model import Ozellik

KOTU = 5.0          # kayip > %5 olan saniye "kotu saniye"
UFUK = 2            # tahmin ufku: onumuzdeki 2 saniye
KOPMA_TUT = 5       # uzun kopmalarin yalnizca ilk 5 saniyesi tutulur
MIN_SATIR = 30


def csv_oku(yol):
    with open(yol, newline="") as f:
        return list(csv.DictReader(f))


def _f(x, varsayilan=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return varsayilan


def temizle(satirlar):
    """Gecersiz kisimlari at. Donus: parcalar listesi (her parca satir listesi) ya da [] + neden."""
    if not satirlar or sum(_f(s["alinan_pkt"], 0) for s in satirlar) == 0:
        return [], "hic paket gelmemis"
    ilk = next(i for i, s in enumerate(satirlar) if _f(s["alinan_pkt"], 0) > 0)
    s = satirlar[ilk:]                                  # yayin baslamadan onceki saniyeler atilir
    parcalar, parca, i = [], [], 0
    while i < len(s):
        if _f(s[i]["alinan_pkt"], 0) == 0:
            j = i
            while j < len(s) and _f(s[j]["alinan_pkt"], 0) == 0:
                j += 1
            parca.extend(s[i:min(j, i + KOPMA_TUT)])    # kopmanin ilk 5 saniyesi
            if j - i > KOPMA_TUT:                       # uzun kopma: sonrasi yeni parca
                parcalar.append(parca); parca = []
            i = j
        else:
            parca.append(s[i]); i += 1
    parcalar.append(parca)
    parcalar = [p for p in parcalar if len(p) >= 10]
    if sum(len(p) for p in parcalar) < MIN_SATIR:
        return [], "cok kisa"
    return parcalar, "ok"


def eski_formul(rssi, kayip_ort, egim, jitter):
    """yer.py'deki ilk (elle yazilmis) tahmin formulu; karsilastirma icin."""
    z = 0.25 * (-rssi - 70.0) + 0.8 * kayip_ort + 0.3 * max(0.0, -egim) + 0.05 * jitter
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def parca_isle(parca):
    """Bir parca icin: ozellik matrisi, eski formul riski, etiket, 'su an kotu' bayragi, zaman."""
    oz = Ozellik(); X, eski, kotu, zaman, rg = [], [], [], [], []
    for r in parca:
        kad = r.get("onayli_kademe") or r.get("istenen_kademe") or 0
        x = oz.ekle(r["rssi_dbm"], r["hava_rssi_dbm"], _f(r["kayip_yuzde"], 0), _f(r["jitter_ms"], 0),
                    _f(r["kbps"], 0), _f(kad, 0), _f(r["alinan_pkt"], 0))
        rg.append(x[0]); rg = rg[-4:]
        eski.append(eski_formul(x[0], x[5], rg[-1] - rg[0], x[8]))
        X.append(x); kotu.append(_f(r["kayip_yuzde"], 0) > KOTU); zaman.append(r["zaman"])
    kotu = np.array(kotu)
    y = np.full(len(parca), np.nan)
    for t in range(len(parca) - UFUK):
        y[t] = float(kotu[t + 1:t + 1 + UFUK].any())
    return np.array(X, float), np.array(eski), y, kotu, zaman


def kayit_isle(yol):
    """Bir CSV kaydi -> (X, eski, y, kotu_simdi, parca_no, zaman) yalnizca etiketi bilinen satirlar."""
    parcalar, neden = temizle(csv_oku(yol))
    if not parcalar:
        return None, neden
    tum = [[], [], [], [], [], []]
    for pno, p in enumerate(parcalar):
        X, e, y, k, z = parca_isle(p)
        m = ~np.isnan(y)
        for liste, deger in zip(tum, (X[m], e[m], y[m], k[m], np.full(m.sum(), pno), np.array(z)[m])):
            liste.append(deger)
    return [np.concatenate(l) for l in tum], "ok"


def olay_baslangiclari(kotu, parca):
    """Kopma baslangici: bu saniye iyi, bir sonraki saniye kotu (ayni parca icinde)."""
    sonraki = np.r_[kotu[1:], False] & np.r_[parca[1:] == parca[:-1], False]
    return (~kotu) & sonraki


def olay_metrik(risk, kotu, parca, y, esik):
    """(>=1 sn once yakalanan oran, >=2 sn once yakalanan oran, olay sayisi, dakikada yanlis alarm)."""
    bas = olay_baslangiclari(kotu, parca)
    alarm = risk > esik
    onceki = np.r_[False, alarm[:-1]] & np.r_[False, parca[1:] == parca[:-1]]
    iyi = ~kotu
    dk = max(iyi.sum() / 60.0, 1e-9)
    yanlis = (alarm & iyi & (y == 0)).sum() / dk
    if bas.sum() == 0:
        return float("nan"), float("nan"), 0, yanlis
    return alarm[bas].mean(), onceki[bas].mean(), int(bas.sum()), yanlis


def ortalama_kesinlik(y, s):
    """Average precision (PR egrisinin altindaki alan), sklearn ile ayni tanim."""
    sira = np.argsort(-s, kind="mergesort"); y = y[sira]; s = s[sira]
    farkli = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[farkli]; fp = (farkli + 1) - tp
    kesinlik = tp / (tp + fp); duyarlilik = tp / max(y.sum(), 1)
    return float(np.sum(np.diff(np.r_[0, duyarlilik]) * kesinlik))


def roc_auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    sira = np.argsort(np.r_[pos, neg], kind="mergesort")
    r = np.empty(len(sira)); r[sira] = np.arange(1, len(sira) + 1)
    # esit skorlar icin ortalama sira
    tum = np.r_[pos, neg]
    for v in np.unique(tum):
        m = tum == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
