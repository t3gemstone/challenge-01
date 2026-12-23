"""test-seti/ üzerindeki ses kliplerini modelden geçirir ve sonuc.json yazar (degerlendir.sh çağırır).

Test seti biçimi (ses için resmî biçim yok; sınıflandırma biçimine uygun, README'de anlatılır):
  test-seti/siniflar.txt                      modelin sınıf sırası: 0 drone_yok, 1 drone
  test-seti/ornekler/<sinif>/<alt_tur>_<oturum>_<no>.wav   16 kHz mono 16 bit WAV, ~10 s
  test-seti/bilgi.csv                         dosya, sinif, alt_tur, oturum, mesafe_m, ... (isteğe bağlı)

`drone` klasörü pozitif, diğerleri negatiftir. Her klip, kart uygulamasındaki (dinle.py) karar kuralıyla
değerlendirilir: 0,5 s'lik pencerelerin son 2 s'lik olasılık ortalaması eşiği geçerse klipte alarm vardır.
Ana metrik klip düzeyinde drone F1'dir. Ek metrikler: duyarlılık, kesinlik, yanlış alarm oranı, alt tür
bazında alarm oranı, ilk alarm süresi.

Kullanım:
  python src/degerlendir.py --test-seti test-seti --cikti /tmp/cikti [--cpu]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ozellik  # noqa: E402
from cikarim import DroneModeli, klip_alarmi, pencereler, wav_oku  # noqa: E402

POZITIF = "drone"


def klipleri_bul(test_seti: Path):
    """[(sinif, alt_tur, yol)] ve sınıf listesi."""
    kok = next((test_seti / ad for ad in ("ornekler", "goruntuler") if (test_seti / ad).is_dir()), None)
    if kok is None:
        sys.exit(f"{test_seti} altında ornekler/ ya da goruntuler/ yok")
    siniflar_yolu = test_seti / "siniflar.txt"
    if siniflar_yolu.is_file():
        siniflar = [s.strip() for s in siniflar_yolu.read_text(encoding="utf-8").splitlines() if s.strip()]
    else:
        siniflar = sorted(d.name for d in kok.iterdir() if d.is_dir())
    bilgi_satiri = {}
    bilgi = test_seti / "bilgi.csv"
    if bilgi.is_file():
        for s in csv.DictReader(bilgi.read_text(encoding="utf-8").splitlines()):
            bilgi_satiri[s["dosya"]] = s
    klipler = []
    for sinif in siniflar:
        for yol in sorted((kok / sinif).glob("*.wav")):
            b = bilgi_satiri.get(f"{sinif}/{yol.name}", {})
            klipler.append((sinif, b.get("alt_tur") or sinif, b.get("mesafe_m", ""), yol, b.get("kaynak") or "bilinmiyor"))
    return klipler, siniflar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True, type=Path)
    ap.add_argument("--cikti", required=True, type=Path)
    ap.add_argument("--model", default=None, help="alternatif ONNX modeli, yalnız CPU")
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine CPU kullan")
    ap.add_argument("--esik", type=float, default=None, help="varsayılan: src/cikarim.py ESIK")
    ap.add_argument("--ortalama-sn", type=float, default=None, help="varsayılan: src/cikarim.py ORTALAMA_SN")
    a = ap.parse_args()
    import cikarim
    esik = cikarim.ESIK if a.esik is None else a.esik
    ortalama_sn = cikarim.ORTALAMA_SN if a.ortalama_sn is None else a.ortalama_sn

    klipler, siniflar = klipleri_bul(a.test_seti)
    if not klipler:
        sys.exit(f"{a.test_seti} altında WAV bulunamadı")

    # Özel ONNX'e varsayılan modelin derlenmiş ağırlıklarını bağlama.
    model = DroneModeli(model_yolu=a.model, artifacts=None, cpu=True) if a.model else DroneModeli(cpu=a.cpu)
    print(f"Model: {model.model_yolu.name}  arka uç: {model.arka_uc}  klip: {len(klipler)}  "
          f"eşik {esik}, ortalama {ortalama_sn} s", flush=True)
    for _ in range(3):  # ısınma (ilk çağrılar ölçüme girmesin)
        model.olasilik(np.zeros(ozellik.PENCERE_ORNEK, dtype=np.float32))

    sureler: list[float] = []
    a.cikti.mkdir(parents=True, exist_ok=True)
    tahminler = []
    alt_sayac: dict[str, list[int]] = {}
    mesafe_sayac: dict[str, list[int]] = {}
    ilk_alarmlar = []
    tp = fp = fn = tn = 0
    t_bas = time.perf_counter()
    kaynaklar = {}
    for sinif, alt, mesafe, yol, kaynak in klipler:
        ol = []
        for p in pencereler(wav_oku(yol)):
            t = time.perf_counter()
            ol.append(model.olasilik(p))
            sureler.append((time.perf_counter() - t) * 1000.0)
        alarm, ilk = klip_alarmi(ol, esik, ortalama_sn)
        gercek = sinif == POZITIF
        tp += gercek and alarm
        fn += gercek and not alarm
        fp += (not gercek) and alarm
        tn += (not gercek) and not alarm
        if gercek and alarm:
            ilk_alarmlar.append(ilk)
        if gercek and mesafe:
            mesafe_sayac.setdefault(mesafe, [0, 0])
            mesafe_sayac[mesafe][0] += alarm
            mesafe_sayac[mesafe][1] += 1
        alt_sayac.setdefault(alt, [0, 0])
        alt_sayac[alt][0] += alarm
        alt_sayac[alt][1] += 1
        sayac = kaynaklar.setdefault(kaynak, {"TP": 0, "FP": 0, "FN": 0, "TN": 0})
        sayac[("TP" if alarm else "FN") if gercek else ("FP" if alarm else "TN")] += 1
        tahminler.append({"kaynak": kaynak, "dosya": f"{sinif}/{yol.name}", "sinif": sinif, "alt_tur": alt, "mesafe_m": mesafe,
                          "alarm": bool(alarm),
                          "ilk_alarm_sn": ilk, "ort_olasilik": round(float(np.mean(ol)), 4),
                          "en_yuksek_olasilik": round(float(np.max(ol)), 4)})
    toplam_sn = time.perf_counter() - t_bas

    kesinlik = tp / (tp + fp) if tp + fp else 0.0
    duyarlilik = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if kesinlik + duyarlilik else 0.0
    yanlis_alarm = fp / (fp + tn) if fp + tn else 0.0
    s = np.array(sureler)
    ek = {
        "duyarlilik_drone_yakalama": round(duyarlilik, 4),
        "kesinlik": round(kesinlik, 4),
        "yanlis_alarm_orani": round(yanlis_alarm, 4),
        "dogruluk": round((tp + tn) / len(klipler), 4),
        "dengeli_dogruluk": round((duyarlilik + (1 - yanlis_alarm)) / 2, 4),
        "ilk_alarm_sn_ortanca": round(float(np.median(ilk_alarmlar)), 2) if ilk_alarmlar else -1,
        "drone_klip": tp + fn, "drone_yok_klip": fp + tn,
        "pencere_sayisi": int(len(s)),
        "esik": esik, "ortalama_sn": ortalama_sn,
        "toplam_sure_sn": round(toplam_sn, 1),
        # Çalışma anındaki gerçek arka uç: 1 = ağ TIDL ile C7x/MMA'da, 0 = CPU'ya düştü.
        "tidl_aktif": int(model.arka_uc.startswith("TIDL")),
        "cpu_is_parcacigi": 0 if model.arka_uc.startswith("TIDL") else int(os.environ.get("CPU_IS_PARCACIGI", "2")),
    }
    for alt, (alarm_say, n) in sorted(alt_sayac.items()):
        ek[f"alarm_orani_{alt}"] = round(alarm_say / n, 4)
    for m, (alarm_say, n) in sorted(mesafe_sayac.items(), key=lambda kv: float(kv[0]) if kv[0].replace(".", "", 1).isdigit() else 1e9):
        ek[f"drone_yakalama_{m}m"] = round(alarm_say / n, 4)
    sonuc = {
        "metrik_adi": "drone_F1_klip",
        "metrik_degeri": round(f1, 4),
        # Gerçek zamanlı akışta her 0,5 s'de bir pencere işlenir. fps: saniyede işlenebilen 0,5 s'lik pencere
        # (log-mel CPU + model). Gerçek zamanlı çalışma için 2 yeterlidir; fazlası boş kalan işlem payıdır.
        "fps": round(1000.0 / float(s.mean()), 2),
        "gecikme_ort_ms": round(float(s.mean()), 3),
        "gecikme_p95_ms": round(float(np.percentile(s, 95)), 3),
        "ornek_sayisi": len(klipler),
        "ek_metrikler": ek,
    }
    (a.cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.cikti / "tahminler.json").write_text(json.dumps(tahminler, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.cikti / "kaynaklar.json").write_text(json.dumps(kaynaklar, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    print(f"Karışıklık: TP={tp} FN={fn} FP={fp} TN={tn}  arka uç: {model.arka_uc}  süre {toplam_sn:.0f} s")


if __name__ == "__main__":
    main()
