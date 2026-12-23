"""Karar kuralını (eşik, ortalama süresi) kendi KALİBRASYON kayıtlarımızla seçer.

Her kalibrasyon kaydı test setiyle aynı biçimde 10 s'lik kliplere bölünür. Her klip için 0,5 s'lik pencere
olasılıkları modelden (ONNX, CPU) alınır ve önbelleğe yazılır; sonra her (eşik, ortalama_sn) için
kart uygulamasıyla aynı kural (src/cikarim.py: klip_alarmi) uygulanır:
  * drone yakalama oranı (drone kliplerinde alarm) ve ilk alarm süresi
  * yanlış alarm oranı (drone olmayan kliplerde alarm), toplam ve alt tür bazında
Öneri: yanlış alarm oranı --hedef-far'ın altında kalan kurallar içinde drone yakalaması en yüksek olan
(eşitlikte daha kısa ortalama, sonra daha yüksek eşik).

Test oturumlarına BAKILMAZ (--kullanim test yalnızca en sonda rapor için, seçim için değil).

Kullanım:
  python training/esik_analizi.py                              # model/drone_mn10.onnx
  python training/esik_analizi.py --model yeni.onnx --etiket yeni
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cikarim import VARSAYILAN_MODEL, DroneModeli, klip_alarmi, pencereler, wav_oku  # noqa: E402
from kayitlar import POZITIF, VERI, kayitlari_listele  # noqa: E402

ESIKLER = [round(x, 2) for x in np.arange(0.4, 0.96, 0.05)]
ORTALAMALAR = [1.0, 2.0, 3.0, 4.0, 5.0]


def olasiliklari_al(model_yolu: Path, kayitlar, klip_sn: float):
    """[(alt_tur, oturum, olasılıklar)] — model ve kayıt değişmedikçe önbellekten."""
    ozet = hashlib.sha1(model_yolu.read_bytes()).hexdigest()[:10]
    onbellek = VERI / "esik" / f"olasilik_{ozet}.json"
    eski = json.loads(onbellek.read_text()) if onbellek.exists() else {}
    model = None
    sonuc, yeni = [], {}
    n = int(klip_sn * 2)  # klip başına pencere sayısı
    for k in kayitlar:
        anahtar = f"{k.yol.name}:{k.yol.stat().st_size}"
        if anahtar in eski:
            ol = eski[anahtar]
        else:
            model = model or DroneModeli(model_yolu, cpu=True)
            ol = [model.olasilik(p) for p in pencereler(wav_oku(k.yol))]
            print(f"  {k.yol.name}: {len(ol)} pencere", flush=True)
        yeni[anahtar] = ol
        for bas in range(0, len(ol) - n + 1, n):
            sonuc.append((k.sinif, k.oturum, ol[bas:bas + n]))
    onbellek.parent.mkdir(parents=True, exist_ok=True)
    onbellek.write_text(json.dumps(yeni))
    return sonuc


def tablo(klipler, esik, ort):
    drone = [klip_alarmi(p, esik, ort) for s, _, p in klipler if s == POZITIF]
    alt: dict[str, list[bool]] = {}
    for s, _, p in klipler:
        if s != POZITIF:
            alt.setdefault(s, []).append(klip_alarmi(p, esik, ort)[0])
    negatif = [x for v in alt.values() for x in v]
    ilk = [t for a, t in drone if a]
    yakalama = float(np.mean([a for a, _ in drone])) if drone else float("nan")
    far = float(np.mean(negatif)) if negatif else float("nan")
    tp, fn = sum(a for a, _ in drone), sum(not a for a, _ in drone)
    fp = sum(negatif)
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"esik": esik, "ortalama_sn": ort, "yakalama": yakalama, "yanlis_alarm": far, "f1": f1,
            "ilk_alarm_sn": float(np.median(ilk)) if ilk else None,
            "alt_tur": {k: float(np.mean(v)) for k, v in sorted(alt.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=VARSAYILAN_MODEL)
    ap.add_argument("--kullanim", default="kalibrasyon", choices=["kalibrasyon", "test", "egitim"])
    ap.add_argument("--klip-sn", type=float, default=10.0)
    ap.add_argument("--hedef-far", type=float, default=0.02, help="kabul edilen en yüksek yanlış alarm oranı")
    ap.add_argument("--etiket", default=None, help="çıktı dosyası adı eki")
    a = ap.parse_args()
    if a.kullanim == "test":
        print("UYARI: test oturumları yalnızca son rapor içindir; eşik buna göre SEÇİLMEZ.")

    kayitlar = [k for k in kayitlari_listele() if k.kullanim == a.kullanim]
    if not kayitlar:
        sys.exit(f"oturumlar.csv'de kullanim={a.kullanim} olan kayıt yok")
    klipler = olasiliklari_al(a.model, kayitlar, a.klip_sn)
    n_poz = sum(s == POZITIF for s, _, _ in klipler)
    print(f"{len(klipler)} klip ({n_poz} drone, {len(klipler) - n_poz} drone yok), model {a.model.name}")

    sonuclar = [tablo(klipler, e, o) for o in ORTALAMALAR for e in ESIKLER]
    uygun = [s for s in sonuclar if not s["yanlis_alarm"] > a.hedef_far]
    # eşitlikte: daha az yanlış alarm, sonra daha hızlı alarm (kısa ortalama), sonra daha yüksek eşik (pay)
    oneri = max(uygun, key=lambda s: (np.nan_to_num(s["yakalama"]), -s["yanlis_alarm"], -s["ortalama_sn"], s["esik"]),
                default=None)
    if oneri is not None and not np.nan_to_num(oneri["yakalama"]) > 0:
        print("UYARI: hiçbir kural drone kliplerinde alarm vermiyor (ya da kalibrasyonda drone kaydı yok); öneri yok.")
        oneri = None

    print(f"\n{'ort_sn':>6} {'esik':>5} {'yakalama':>9} {'yanlis_al':>9} {'F1':>6} {'ilk_al_s':>8}  alt türlerde alarm")
    for s in sonuclar:
        isaret = " <== öneri" if s is oneri else ""
        alt = " ".join(f"{k}:{v:.2f}" for k, v in s["alt_tur"].items() if v > 0)
        ilk = f"{s['ilk_alarm_sn']:.1f}" if s["ilk_alarm_sn"] is not None else "-"
        print(f"{s['ortalama_sn']:6.1f} {s['esik']:5.2f} {s['yakalama']:9.3f} {s['yanlis_alarm']:9.3f} "
              f"{s['f1']:6.3f} {ilk:>8}  {alt}{isaret}")
    if oneri:
        print(f"\nÖNERİ: ortalama {oneri['ortalama_sn']} s, eşik {oneri['esik']} -> yakalama "
              f"{oneri['yakalama']:.3f}, yanlış alarm {oneri['yanlis_alarm']:.3f}. "
              "src/cikarim.py içindeki ESIK / ORTALAMA_SN'ye yazın.")
    else:
        print(f"\nHiçbir kural yanlış alarmı {a.hedef_far} altında tutamadı: --hedef-far yükseltin ya da modeli iyileştirin.")

    cikti = VERI / "esik" / f"esik_{a.kullanim}{'_' + a.etiket if a.etiket else ''}.json"
    cikti.write_text(json.dumps({"model": a.model.name, "oneri": oneri, "tum": sonuclar}, indent=1,
                                ensure_ascii=False), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for o in ORTALAMALAR:
            ss = [s for s in sonuclar if s["ortalama_sn"] == o]
            ax.plot([s["yanlis_alarm"] for s in ss], [s["yakalama"] for s in ss], "o-", ms=3, label=f"{o:.0f} s ortalama")
        if oneri:
            ax.plot(oneri["yanlis_alarm"], oneri["yakalama"], "k*", ms=12, label="seçilen")
        ax.set_xlabel("Yanlış alarm oranı (drone olmayan klipler)")
        ax.set_ylabel("Drone yakalama oranı")
        ax.set_title(f"Karar kuralı: {a.kullanim} oturumları, 10 s klipler")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(cikti.with_suffix(".png"), dpi=150)
        print(f"Grafik: {cikti.with_suffix('.png')}")
    except ImportError:
        pass
    print(f"Sonuçlar: {cikti}")


if __name__ == "__main__":
    main()
