"""Kesintisiz akışta saatlik yanlış alarm: test paketinin drone olmayan klipleri art arda tek WAV yapılır,
kartta dinle.py ile işlenir, oturum raporundaki alarm başlangıçları kaynak kliplere eşlenir.

  # 1) WAV ve klip listesi (kartta ya da laptopta; yalnız standart kütüphane)
  python3 training/negatif_akis.py birlestir test-seti /tmp/negatif_akis.wav
  # 2) kartta, TIDL ile (--hizli: gerçek zamanı beklemeden; karar kuralı canlı kullanımla aynı)
  sudo bash -c 'source /opt/t3-edgeai-env && python3 src/dinle.py --wav /tmp/negatif_akis.wav --hizli \
      --drone-yok --rapor /tmp/negatif_akis_rapor.json'
  # 3) özet (scipy gerekir)
  python training/negatif_akis.py ozet /tmp/negatif_akis_rapor.json /tmp/negatif_akis.wav.liste [--cikti x.json]

dinle.py raporu akışta tamamen sessiz (sıfır) pencere görünce yanlis_alarm_saat alanını boş bırakır (mikrofon
kopması gibi); bazı test klipleri sayısal sessizlik içerdiği için oran burada alarm başlangıçlarından hesaplanır.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import wave
from pathlib import Path

KLASOR = Path(__file__).resolve().parents[1]


def birlestir(test_seti: Path, cikti: Path):
    dosyalar = sorted(glob.glob(str(test_seti / "ornekler" / "drone_yok" / "*.wav")))
    with wave.open(str(cikti), "wb") as c:
        c.setnchannels(1)
        c.setsampwidth(2)
        c.setframerate(16000)
        for d in dosyalar:
            with wave.open(d) as w:
                assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000), d
                c.writeframes(w.readframes(w.getnframes()))
    Path(str(cikti) + ".liste").write_text(
        "\n".join(os.path.relpath(d, test_seti / "ornekler").replace(os.sep, "/") for d in dosyalar), encoding="utf-8")
    print(len(dosyalar), "klip ->", cikti)


def ozet(rapor_yolu: Path, liste_yolu: Path, bilgi_yolu: Path, cikti: Path | None):
    from scipy.stats import chi2

    rapor = json.loads(rapor_yolu.read_text(encoding="utf-8"))
    liste = [s.split("ornekler/")[-1] for s in liste_yolu.read_text(encoding="utf-8").split("\n") if s]
    with open(bilgi_yolu, newline="", encoding="utf-8") as f:
        bilgi = {r["dosya"]: r for r in csv.DictReader(f)}
    # Klipler art arda eklendiği için başlangıç saniyesinden klip bulunur (her klibin süresi bilgi.csv'de).
    sinir, t = [], 0.0
    for d in liste:
        sinir.append((t, d))
        t += float(bilgi[d]["sure_sn"])

    def klip(sn):
        return [d for bas, d in sinir if bas <= sn][-1]

    sure = collections.Counter()
    for d in liste:
        sure[bilgi[d]["kaynak"]] += float(bilgi[d]["sure_sn"])
    olaylar = []
    say = collections.Counter()
    for bas, bit in rapor["alarm_araliklari_sn"]:
        d = klip(bas)
        olaylar.append({"baslangic_sn": bas, "bitis_sn": bit, "klip": d, "alt_tur": bilgi[d]["alt_tur"]})
        say[bilgi[d]["kaynak"]] += 1
    n, saat = len(olaylar), rapor["ses_sn"] / 3600
    alt, ust = chi2.ppf(0.025, 2 * n) / 2 if n else 0.0, chi2.ppf(0.975, 2 * n + 2) / 2
    sonuc = {
        "ses_dk": round(rapor["ses_sn"] / 60, 1), "klip": len(liste), "arka_uc": rapor.get("arka_uc"),
        "esik": rapor.get("esik"), "ortalama_sn": rapor.get("ortalama_sn"),
        "alarm_baslangici": n, "farkli_klip": len({o["klip"] for o in olaylar}),
        "yanlis_alarm_saat": round(n / saat, 1),
        "yanlis_alarm_saat_95": [round(alt / saat, 1), round(ust / saat, 1)],
        "alarm_suresi_sn": rapor.get("alarm_suresi_sn"),
        "islem_ort_ms": rapor.get("islem_ort_ms"), "islem_p95_ms": rapor.get("islem_p95_ms"),
        "kaynak": {k: {"dk": round(sure[k] / 60, 1), "alarm": say[k], "saatte": round(say[k] / (sure[k] / 3600), 1)}
                   for k in sorted(sure)},
        "olaylar": olaylar,
    }
    print(json.dumps({k: v for k, v in sonuc.items() if k != "olaylar"}, indent=1, ensure_ascii=False))
    if cikti:
        cikti.write_text(json.dumps(sonuc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    alt = ap.add_subparsers(dest="komut", required=True)
    b = alt.add_parser("birlestir")
    b.add_argument("test_seti", type=Path)
    b.add_argument("cikti", type=Path)
    o = alt.add_parser("ozet")
    o.add_argument("rapor", type=Path)
    o.add_argument("liste", type=Path)
    o.add_argument("--bilgi", type=Path, default=KLASOR / "test-seti" / "bilgi.csv")
    o.add_argument("--cikti", type=Path)
    a = ap.parse_args()
    if a.komut == "birlestir":
        birlestir(a.test_seti, a.cikti)
    else:
        ozet(a.rapor, a.liste, a.bilgi, a.cikti)


if __name__ == "__main__":
    main()
