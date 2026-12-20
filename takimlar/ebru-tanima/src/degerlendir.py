"""
test-seti/ üzerindeki tüm görselleri modelden geçirir, doğruluğu (accuracy), sınıf başına
F1 skorunu, FPS'i ve gecikmeyi (latency) ölçer, sonuc.json yazar.

Kullanım:
    python3 src/degerlendir.py --test-seti test-seti --sonuc cikti/sonuc.json [--cpu]
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebru_model as em

ap = argparse.ArgumentParser()
ap.add_argument("--test-seti", required=True)
ap.add_argument("--sonuc", required=True)
ap.add_argument("--cpu", action="store_true", help="TIDL yerine yalnızca CPU kullan")
a = ap.parse_args()

siniflar = em.siniflari_oku(os.path.join(a.test_seti, "siniflar.txt"))
model_siniflari = em.siniflari_oku()
assert siniflar == model_siniflari, f"Sınıf sırası farklı: {siniflar} / {model_siniflari}"

ornekler = []
for i, s in enumerate(siniflar):
    d = os.path.join(a.test_seti, "goruntuler", s)
    if not os.path.isdir(d):
        continue
    for f in sorted(os.listdir(d)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            ornekler.append((os.path.join(d, f), i))
print(f"{len(ornekler)} test görseli bulundu")

oturum, saglayici = em.oturum_ac(zorla_cpu=a.cpu)
print("Çalıştırma sağlayıcısı:", saglayici)

# Isınma (warm-up): ilk çalıştırmalar yavaş olur, ölçüme katmıyoruz.
ilk = em.dosyadan_hazirla(ornekler[0][0])
for _ in range(3):
    em.tahmin_et(oturum, ilk)

gercek, tahmin, sureler = [], [], []
satirlar = []
for yol, etiket in ornekler:
    x = em.dosyadan_hazirla(yol)
    t0 = time.perf_counter()
    p = em.tahmin_et(oturum, x)            # yalnızca model çalışma süresi ölçülür
    sureler.append((time.perf_counter() - t0) * 1000)
    gercek.append(etiket); tahmin.append(int(np.argmax(p)))
    satirlar.append(f"{os.path.relpath(yol, a.test_seti)},{siniflar[etiket]},{siniflar[tahmin[-1]]},{p.max():.3f}")

gercek, tahmin = np.array(gercek), np.array(tahmin)
dogruluk = float((gercek == tahmin).mean())
ek = {}
f1ler = []
for i, s in enumerate(siniflar):
    tp = int(((tahmin == i) & (gercek == i)).sum())
    fp = int(((tahmin == i) & (gercek != i)).sum())
    fn = int(((tahmin != i) & (gercek == i)).sum())
    kesinlik = tp / (tp + fp) if tp + fp else 0.0     # precision
    duyarlilik = tp / (tp + fn) if tp + fn else 0.0   # recall
    f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if kesinlik + duyarlilik else 0.0
    f1ler.append(f1)
    ek[f"f1_{s}"] = round(f1, 4)
ek["makro_f1"] = round(float(np.mean(f1ler)), 4)
ek["tidl_kullanildi"] = 1 if saglayici == "TIDLExecutionProvider" else 0

sureler = np.array(sureler)
sonuc = {
    "metrik_adi": "dogruluk (top-1 accuracy)",
    "metrik_degeri": round(dogruluk, 4),
    "fps": round(1000 / sureler.mean(), 2),
    "gecikme_ort_ms": round(float(sureler.mean()), 2),
    "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 2),
    "ornek_sayisi": int(len(ornekler)),
    "ek_metrikler": ek,
}
os.makedirs(os.path.dirname(os.path.abspath(a.sonuc)), exist_ok=True)
with open(a.sonuc, "w", encoding="utf-8") as f:
    json.dump(sonuc, f, ensure_ascii=False, indent=2)
with open(os.path.join(os.path.dirname(os.path.abspath(a.sonuc)), "tahminler.csv"), "w", encoding="utf-8") as f:
    f.write("dosya,gercek,tahmin,guven\n" + "\n".join(satirlar) + "\n")
print(json.dumps(sonuc, ensure_ascii=False, indent=2))
