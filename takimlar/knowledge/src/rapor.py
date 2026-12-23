"""dinle.py tarafından üretilen CSV ve JSON'dan tek dosyalık çevrimdışı oturum raporu."""
import argparse
import csv
import json
from pathlib import Path


def olustur(csv_yolu, json_yolu, hedef):
    bilgi = json.loads(json_yolu.read_text(encoding="utf-8"))
    kimlik = bilgi.pop("oturum")
    with csv_yolu.open(encoding="utf-8", newline="") as f:
        veri = []
        for r in csv.DictReader(f):
            if r["oturum"] != kimlik:
                raise ValueError("CSV ve özet ayrı oturumlara ait")
            veri.append([float(r["ses_sn"]), float(r["ortalama"]), float(r["esik"]), int(r["alarm"]),
                         float(r["dbfs"]), float(r["gecikme_ms"]), r["sinyal"], int(r["ogrenme"]),
                         int(r["hazir"])])
    if not veri or len(veri) != bilgi["pencere"] or veri[-1][0] != bilgi["ses_sn"]:
        raise ValueError("CSV ve özetin süreleri veya pencere sayıları uyuşmuyor")
    if sum(r[3] and (not i or not veri[i-1][3]) for i, r in enumerate(veri)) != bilgi["alarm_baslangici"]:
        raise ValueError("Alarm sayıları uyuşmuyor")
    # Yalnız ölçümler ve kaynak türü. Ham ses, cihaz adı, dosya yolu ve duvar saati eklenmez.
    tur = "WAV" if "dosya " in bilgi.pop("kaynak") else "Mikrofon"
    icerik = json.dumps([tur, bilgi, veri], ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    sablon = Path(__file__).with_name("rapor.html").read_text(encoding="utf-8")
    with hedef.open("x", encoding="utf-8") as f:
        f.write(sablon.replace("__OTURUM__", icerik))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for ad in ("csv", "ozet", "hedef"):
        ap.add_argument(ad, type=Path)
    args = ap.parse_args()
    olustur(args.csv, args.ozet, args.hedef)
