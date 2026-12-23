#!/usr/bin/env python3
"""
Kayip tahmin modelini egitir.

  python3 training/egit.py <kayit_klasoru> [--cikti model/]

- <kayit_klasoru>: yer.py'nin yazdigi kayit_*.csv dosyalari (yer istasyonunda ~/baglanti_kayit/)
- training/test_kayitlari.txt'deki kayitlar egitime ALINMAZ (test-seti/ bunlardan uretilir).
- Kayit bazli capraz dogrulama ile eski formul, lojistik regresyon ve kucuk MLP karsilastirilir;
  secilen model tum egitim verisiyle egitilip model/model.json (+ model.onnx) olarak yazilir.
Gereken: numpy, scikit-learn (PC'de); ONNX icin skl2onnx (istege bagli).
"""
import argparse, glob, json, os, sys
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "src"))
from kayip_model import Ozellik
from veri import kayit_isle, olay_metrik, ortalama_kesinlik, roc_auc, UFUK, KOTU

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ATLA = ("kayit_deneme_", "kayit_test_")    # ilk gunun hata ayiklama oturumlari


def test_listesi():
    with open(os.path.join(KOK, "training", "test_kayitlari.txt")) as f:
        return {l.strip() for l in f if l.strip() and not l.startswith("#")}


def yukle(klasor, test):
    X, E, Y, K, P, G, ozet = [], [], [], [], [], [], []
    for yol in sorted(glob.glob(os.path.join(klasor, "kayit_*.csv"))):
        ad = os.path.basename(yol)[:-4]
        if ad in test:
            ozet.append((ad, "test seti (egitime alinmadi)")); continue
        if ad.startswith(ATLA):
            ozet.append((ad, "deneme oturumu")); continue
        r, neden = kayit_isle(yol)
        if r is None:
            ozet.append((ad, neden)); continue
        x, e, y, k, p, _ = r
        X.append(x); E.append(e); Y.append(y); K.append(k); P.append(p + 1000 * len(G)); G += [ad] * len(y)
        ozet.append((ad, f"egitim: {len(y)} sn"))
    return (np.concatenate(X), np.concatenate(E), np.concatenate(Y), np.concatenate(K),
            np.concatenate(P), np.array(G), ozet)


def esik_sec(r, k, p, y, hedef_yanlis=1.0):
    for e in np.linspace(0.02, 0.98, 97):
        if olay_metrik(r, k, p, y, e)[3] <= hedef_yanlis:
            return float(e)
    return 0.98


def main():
    a = argparse.ArgumentParser(); a.add_argument("klasor"); a.add_argument("--cikti", default=os.path.join(KOK, "model"))
    a = a.parse_args()
    X, eski, y, kotu, parca, grup, ozet = yukle(a.klasor, test_listesi())
    for ad, d in ozet:
        print(f"  {ad:40s} {d}")
    print(f"Egitim: {len(y)} sn, {int(y.sum())} pozitif, {len(set(grup))} kayit")

    modeller = {
        "lojistik": lambda: LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000),
        "mlp": lambda: MLPClassifier(hidden_layer_sizes=(16,), alpha=1e-2, max_iter=3000, random_state=0),
    }
    sonuc = {"eski_formul": eski}
    for ad, mu in modeller.items():                    # kayit bazli capraz dogrulama
        p = np.zeros(len(y))
        for g in np.unique(grup):
            te = grup == g; tr = ~te
            sc = StandardScaler().fit(X[tr])
            p[te] = mu().fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        sonuc[ad] = p
    print(f"{'model':12s} {'PR-AUC':>7s} {'ROC-AUC':>7s} {'esik':>5s} {'>=1sn':>6s} {'>=2sn':>6s} {'yanlis/dk':>9s}")
    secim = {}
    for ad, r in sonuc.items():
        e = esik_sec(r, kotu, parca, y)
        y1, y2, n, ya = olay_metrik(r, kotu, parca, y, e)
        secim[ad] = (ortalama_kesinlik(y, r), e)
        print(f"{ad:12s} {ortalama_kesinlik(y, r):7.3f} {roc_auc(y, r):7.3f} {e:5.2f} {y1:6.2f} {y2:6.2f} {ya:9.2f}")

    ad = max(modeller, key=lambda k: secim[k][0])
    sc = StandardScaler().fit(X)
    m = modeller[ad]().fit(sc.transform(X), y)
    if ad == "lojistik":
        katman = [[m.coef_.T.tolist(), m.intercept_.tolist()]]
    else:
        katman = [[W.tolist(), b.tolist()] for W, b in zip(m.coefs_, m.intercepts_)]
    esik = round(secim[ad][1] + 0.1, 2)   # sahada salinimi azaltmak icin capraz dogrulama esiginden biraz yukari
    os.makedirs(a.cikti, exist_ok=True)
    with open(os.path.join(a.cikti, "model.json"), "w") as f:
        json.dump(dict(tur=ad, ozellikler=Ozellik.ADLAR, olcek_ort=sc.mean_.tolist(),
                       olcek_std=[s if s > 0 else 1.0 for s in sc.scale_.tolist()], katmanlar=katman,
                       esik=esik, ufuk_sn=UFUK, kotu_kayip=KOTU), f, indent=1)
    print(f"Secilen: {ad}, esik {esik} -> {a.cikti}/model.json")
    try:
        from sklearn.pipeline import Pipeline
        from skl2onnx import to_onnx
        onx = to_onnx(Pipeline([("olcek", sc), ("model", m)]), X[:1].astype(np.float32),
                      options={id(m): {"zipmap": False}})
        with open(os.path.join(a.cikti, "model.onnx"), "wb") as f:
            f.write(onx.SerializeToString())
        print("model.onnx yazildi")
    except Exception as e:
        print("ONNX atlandi:", e)


if __name__ == "__main__":
    main()
