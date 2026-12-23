"""Test paketi metriklerinin %95 güven aralıkları (bootstrap). Kartın tahminler.json çıktısını okur.

Klip düzeyi: 410 klip yerine konarak yeniden örneklenir. Klipler bağımsız sayılır, aralık iyimserdir.
Oturum düzeyi: aynı kayıt oturumundan gelen klipler birlikte seçilir (küme bootstrap). Aynı kaydın
parçaları birbirine benzediği için bu aralık daha gerçekçidir ve README'de bu kullanılır.

Kullanım:
  python training/guven_araligi.py <tahminler.json> [--bilgi test-seti/bilgi.csv] [--n 10000] [--cikti x.json]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

KLASOR = Path(__file__).resolve().parents[1]


def metrikler(y, a):
    """y: gerçek drone mu, a: alarm var mı (bool dizileri). Dönüş: F1, duyarlılık, yanlış alarm oranı."""
    tp = np.sum(y & a, axis=-1)
    fp = np.sum(~y & a, axis=-1)
    fn = np.sum(y & ~a, axis=-1)
    tn = np.sum(~y & ~a, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = 2 * tp / (2 * tp + fp + fn)
        duy = tp / (tp + fn)
        ya = fp / (fp + tn)
    return {"F1": f1, "duyarlilik": duy, "yanlis_alarm": ya}


def aralik(degerler):
    d = np.asarray(degerler, dtype=float)
    d = d[np.isfinite(d)]
    return [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tahminler", type=Path)
    ap.add_argument("--bilgi", type=Path, default=KLASOR / "test-seti" / "bilgi.csv")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cikti", type=Path)
    a = ap.parse_args()

    klipler = json.loads(a.tahminler.read_text(encoding="utf-8"))
    with open(a.bilgi, newline="", encoding="utf-8") as f:
        oturum_of = {r["dosya"]: r["oturum"] for r in csv.DictReader(f)}
    y = np.array([k["sinif"] == "drone" for k in klipler])
    al = np.array([bool(k["alarm"]) for k in klipler])
    oturum = np.array([oturum_of[k["dosya"]] for k in klipler])
    rng = np.random.default_rng(a.tohum)

    nokta = {k: round(float(v), 4) for k, v in metrikler(y, al).items()}

    # Klip düzeyi: (n, 410) indeks matrisi
    idx = rng.integers(0, len(y), size=(a.n, len(y)))
    klip = metrikler(y[idx], al[idx])

    # Oturum düzeyi: oturumlar yerine konarak seçilir, seçilen oturumun bütün klipleri girer.
    adlar, ters = np.unique(oturum, return_inverse=True)
    grup = [np.flatnonzero(ters == g) for g in range(len(adlar))]
    # Oturum başına sayımlar, her bootstrap örneğinde seçilen oturumların sayımları toplanır.
    say = np.array([[np.sum(y[g] & al[g]), np.sum(~y[g] & al[g]), np.sum(y[g] & ~al[g]), np.sum(~y[g] & ~al[g])]
                    for g in grup])
    secim = rng.integers(0, len(grup), size=(a.n, len(grup)))
    tp, fp, fn, tn = say[secim].sum(axis=1).T
    with np.errstate(invalid="ignore", divide="ignore"):
        otr = {"F1": 2 * tp / (2 * tp + fp + fn), "duyarlilik": tp / (tp + fn), "yanlis_alarm": fp / (fp + tn)}

    rapor = {
        "klip_sayisi": int(len(y)), "oturum_sayisi": int(len(adlar)), "bootstrap": a.n, "tohum": a.tohum,
        "nokta": nokta,
        "klip_duzeyi_95": {k: aralik(v) for k, v in klip.items()},
        "oturum_duzeyi_95": {k: aralik(v) for k, v in otr.items()},
    }
    print(json.dumps(rapor, indent=1, ensure_ascii=False))
    if a.cikti:
        a.cikti.write_text(json.dumps(rapor, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
