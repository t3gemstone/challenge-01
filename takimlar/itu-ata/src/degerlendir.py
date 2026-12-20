#!/usr/bin/env python3
"""
Kayip tahmin modelini test-seti/ ile degerlendirir ve sonuc.json yazar.
  python3 src/degerlendir.py --test-seti test-seti --model model/model.json --sonuc sonuc.json

Her kayit, sahadaki gibi saniye saniye modele verilir (yer.py ile ayni ozellik kodu).
Ana metrik: PR-AUC (ortalama kesinlik) - "onumuzdeki 2 sn icinde kayip > %5 olacak mi?" sorusu icin.
"""
import argparse, csv, glob, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kayip_model import Model
from veri import kayit_isle, olay_metrik, ortalama_kesinlik, roc_auc

ESKI_ESIK = 0.6   # eski formulun yer.py'de kullandigi esik


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--test-seti", required=True); a.add_argument("--model", required=True)
    a.add_argument("--sonuc", required=True)
    a = a.parse_args()
    model = Model(a.model)

    Y, K, P, R, E, sureler, kayitlar = [], [], [], [], [], [], {}
    for yol in sorted(glob.glob(os.path.join(a.test_seti, "girdi", "*.csv"))):
        ad = os.path.basename(yol)[:-4]
        r, neden = kayit_isle(yol)
        if r is None:
            raise SystemExit(f"{ad}: {neden}")
        X, eski, _, _, parca, zaman = r
        with open(os.path.join(a.test_seti, "hedef", ad + ".csv"), newline="") as f:
            h = list(csv.DictReader(f))
        assert [s["zaman"] for s in h] == list(zaman), f"{ad}: hedef ile girdi zamanlari uyusmuyor"
        risk = np.empty(len(X))
        for i, x in enumerate(X):
            t = time.perf_counter()
            risk[i] = model.risk(list(x))
            sureler.append((time.perf_counter() - t) * 1000.0)
        y = np.array([int(s["etiket"]) for s in h], float)
        k = np.array([s["kotu_simdi"] == "1" for s in h])
        p = np.array([int(s["parca"]) for s in h]) + 1000 * len(kayitlar)
        kayitlar[ad] = {"saniye": len(y), "pozitif": int(y.sum())}
        Y.append(y); K.append(k); P.append(p); R.append(risk); E.append(eski)
    y, k, p, r, e = map(np.concatenate, (Y, K, P, R, E))

    ap, ap_e = ortalama_kesinlik(y, r), ortalama_kesinlik(y, e)
    y1, y2, n_olay, ya = olay_metrik(r, k, p, y, model.esik)
    e1, e2, _, eya = olay_metrik(e, k, p, y, ESKI_ESIK)
    s = np.array(sureler)
    sonuc = {
        "metrik_adi": "PR-AUC (2 sn icinde kayip > %5 tahmini)",
        "metrik_degeri": round(ap, 4),
        "fps": round(1000.0 / s.mean(), 1),
        "gecikme_ort_ms": round(float(s.mean()), 4),
        "gecikme_p95_ms": round(float(np.percentile(s, 95)), 4),
        "ornek_sayisi": int(len(y)),
        "ek_metrikler": {
            "roc_auc": round(roc_auc(y, r), 4),
            "kopma_sayisi": n_olay,
            "kopmayi_en_az_1sn_once_yakalama": round(y1, 4),
            "kopmayi_en_az_2sn_once_yakalama": round(y2, 4),
            "yanlis_alarm_dakikada": round(ya, 3),
            "esik": model.esik,
            "eski_formul_pr_auc": round(ap_e, 4),
            "eski_formul_roc_auc": round(roc_auc(y, e), 4),
            "eski_formul_1sn_once_yakalama": round(e1, 4),
            "eski_formul_2sn_once_yakalama": round(e2, 4),
            "eski_formul_yanlis_alarm_dakikada": round(eya, 3),
            "pozitif_orani": round(float(y.mean()), 4),
            "hizlandirici_kullanildi": 0,
        },
    }
    # Ikinci model: super cozunurluk (QuickSR x2, C7x/MMA hizlandiricisinda)
    kok = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sr_model = os.path.join(kok, "model", "sr", "quicksr_x2_360x480.onnx")
    if os.path.isdir(os.path.join(a.test_seti, "sr")) and os.path.exists(sr_model):
        from sr_degerlendir import degerlendir as sr_degerlendir
        sr = sr_degerlendir(os.path.join(a.test_seti, "sr"), sr_model, os.path.join(kok, "model", "sr", "artifacts"))
        if sr:
            sonuc["ek_metrikler"].update(sr)
            sonuc["ek_metrikler"]["hizlandirici_kullanildi"] = sr["sr_hizlandirici_kullanildi"]
    os.makedirs(os.path.dirname(os.path.abspath(a.sonuc)), exist_ok=True)
    with open(a.sonuc, "w") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)
    with open(os.path.join(os.path.dirname(os.path.abspath(a.sonuc)), "kayitlar.json"), "w") as f:
        json.dump(kayitlar, f, indent=2)
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
