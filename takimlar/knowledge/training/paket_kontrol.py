"""Test paketini değiştirmeden denetler. Yalnız Python standart kütüphanesi."""
import argparse
import csv
import hashlib
import wave
from collections import Counter
from pathlib import Path

from kayitlar import oturumlari_oku

TAKIM = Path(__file__).resolve().parents[1]
SINIFLAR = ["drone_yok", "drone"]


def denetle(dizin, oturumlar):
    hatalar = []
    for ad in ("siniflar.txt", "bilgi.csv", "ornekler"):
        if not (dizin / ad).exists():
            hatalar.append(f"Eksik: {dizin / ad}")
    if hatalar:
        return hatalar
    if (dizin / "siniflar.txt").read_text(encoding="utf-8").splitlines() != SINIFLAR:
        hatalar.append("Sınıf sırası drone_yok, drone olmalı")
    kok = dizin / "ornekler"
    dosyalar = {p.relative_to(kok).as_posix(): p for p in kok.rglob("*") if p.is_file()}
    gorulen, ozetler = set(), {}
    sayim = Counter()
    with (dizin / "bilgi.csv").open(encoding="utf-8", newline="") as f:
        tablo = csv.DictReader(f)
        gerekli = set("dosya sinif alt_tur oturum mesafe_m ortam kaynak sure_sn".split())
        eksik = gerekli.difference(tablo.fieldnames or [])
        if eksik:
            return ["CSV sütunları eksik: " + ", ".join(sorted(eksik))]
        for i, satir in enumerate(tablo, 2):
            ad = satir["dosya"] or ""
            sinif, alt = satir["sinif"], satir["alt_tur"]
            if ad in gorulen:
                hatalar.append(f"Tekrar eden CSV yolu: {ad}")
            gorulen.add(ad)
            if ad not in dosyalar:
                hatalar.append(f"Satır {i}, WAV bulunamadı: {ad}")
                continue
            yol = dosyalar[ad]
            if (sinif not in SINIFLAR or ad != f"{sinif}/{yol.name}" or yol.suffix != ".wav"
                    or (alt == "drone") != (sinif == "drone")):
                hatalar.append(f"Sınıf veya yol hatası: {ad}")
            bilgi = oturumlar.get((alt, satir["oturum"]), {})
            if (bilgi.get("kullanim") != "test" or not satir["kaynak"]
                    or bilgi.get("kaynak") != satir["kaynak"]):
                hatalar.append(f"Test ataması veya kaynak uyuşmuyor: {ad}")
            sayim[sinif, satir["kaynak"] or "?"] += 1
            try:
                with wave.open(str(yol), "rb") as w:
                    if (w.getparams()[:4] != (1, 2, 16000, 160000)
                            or float(satir["sure_sn"] or 0) != 10):
                        hatalar.append(f"Beklenen 10 s, mono, 16 bit, 16 kHz: {ad}")
                        continue
                    ham = w.readframes(160000)
                if len(ham) != 320000:
                    hatalar.append(f"Eksik PCM verisi: {ad}")
                ozet = hashlib.sha256(ham).digest()
                if ozet in ozetler:
                    hatalar.append(f"Aynı ses: {ozetler[ozet]} ve {ad}")
                ozetler[ozet] = ad
            except (wave.Error, EOFError, OSError, ValueError) as hata:
                hatalar.append(f"{ad}: {hata}")
    for ad in sorted(dosyalar.keys() - gorulen):
        hatalar.append(f"CSV dışında dosya: {ad}")
    for sinif in SINIFLAR:
        if not any(s == sinif for s, _ in sayim):
            hatalar.append(f"Boş sınıf: {sinif}")
    for (sinif, kaynak), n in sorted(sayim.items()):
        print(f"{sinif} / {kaynak}: {n}")
    return hatalar


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hedef", type=Path, default=TAKIM / "test-seti")
    args = ap.parse_args()
    sorunlar = denetle(args.hedef, oturumlari_oku())
    for sorun in sorunlar:
        print("HATA", sorun)
    print(f"Paket kontrolü: {len(sorunlar)} hata")
    raise SystemExit(int(bool(sorunlar)))
