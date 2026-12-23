"""v6: freesound_id_indir.py ile inen klipleri kayıt düzenine yerleştirir ve oturum listesini üretir.

* Oturum = Freesound kayıt sahibi (fs-<yazar>): bir kişinin bütün klipleri aynı bölüme gider.
* Bölme deterministik ve sonuçlara bakılmadan yapılır: yazarlar sha256(yazar) sırasıyla dolaşılır, en az
  10 s'lik klibi olan yazarlar kalibrasyona alınır, kalibrasyondaki toplam süre drone süresinin %30'unu
  geçince kalanlar eğitime gider (kalibrasyon kesitleri 10 s olduğu için daha kısa klipler kalibrasyona
  katkı vermez). Teste hiçbiri gitmez.
* Zor negatifler (helikopter, uçak, scooter) burada yerleştirilmez: 7 klip kaynak başına eşit payla
  çok tekrarlanırdı. ek_negatif.py ile ayrı pakete (ek-zor, küçük pay) girer.
* Çıktı oturum listesi: oturumlar_v3a.csv + Freesound satırları -> --cikti (varsayılan oturumlar_v6.csv).

Kullanım:
    python training/freesound_v6_yerlestir.py            # kuru çalıştırma: bölmeyi yazdırır
    python training/freesound_v6_yerlestir.py --yaz      # WAV'ları kayitlar/ altına kopyalar, CSV yazar
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import wave
from collections import defaultdict
from pathlib import Path

from kayitlar import KAYIT_DIZINI, KLASOR, VERI

KAYNAK = "freesound_ccby"
KAL_PAYI = 0.30
EN_UZUN_SN = 180  # tek kişinin saatlik kayıtları veriyi domine etmesin: uzun klibin ortasından en çok 3 dk
HARIC_ID = {"621251": "tek rotorlu RC helikopter (Eachine E130), çok rotorlu drone değil"}


def oku(sinif: str) -> list[dict]:
    yol = VERI / "freesound" / sinif / "liste.csv"
    return [r for r in csv.DictReader(open(yol, encoding="utf-8")) if r["durum"] == "tamam" and r["id"] not in HARIC_ID]


def slug(ad: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", ad.lower())[:24] or "bilinmiyor"


def sure(yol: Path) -> float:
    with wave.open(str(yol), "rb") as w:
        return min(w.getnframes() / w.getframerate(), EN_UZUN_SN)


def kopyala(kaynak: Path, hedef: Path) -> None:
    """16 kHz mono 16 bit WAV; EN_UZUN_SN'den uzunsa ortadan kesilir."""
    with wave.open(str(kaynak), "rb") as w:
        if w.getparams()[:3] != (1, 2, 16000):
            raise SystemExit(f"Mono 16 bit 16 kHz gerekli: {kaynak}")
        n, en = w.getnframes(), EN_UZUN_SN * 16000
        bas = max(0, (n - en) // 2)
        w.setpos(bas)
        ham = w.readframes(min(n, en))
    with wave.open(str(hedef), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(ham)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaz", action="store_true")
    ap.add_argument("--taban", type=Path, default=KLASOR / "oturumlar_v3a.csv")
    ap.add_argument("--cikti", type=Path, default=KLASOR / "oturumlar_v6.csv")
    a = ap.parse_args()

    dronlar = oku("drone_ek")
    yazarlar = defaultdict(list)
    for r in dronlar:
        r["_yol"] = VERI / "freesound" / "drone_ek" / f"{r['id']}.wav"
        r["_sn"] = sure(r["_yol"])
        yazarlar[slug(r["yazar"])].append(r)
    toplam = sum(r["_sn"] for r in dronlar)
    kal, kal_sn = set(), 0.0
    for y in sorted(yazarlar, key=lambda y: hashlib.sha256(y.encode()).hexdigest()):
        if kal_sn >= KAL_PAYI * toplam:
            break
        katki = sum(r["_sn"] // 10 * 10 for r in yazarlar[y])
        if katki > 0:
            kal.add(y)
            kal_sn += katki

    satirlar, kopyalar = [], []
    for y, rs in sorted(yazarlar.items()):
        kullanim = "kalibrasyon" if y in kal else "egitim"
        lis = sorted({r["lisans"] for r in rs})
        notlar = sorted({r["not"] for r in rs})
        satirlar.append(["drone", f"fs-{y}", kullanim, "", "cesitli", KAYNAK,
                         f"Freesound {rs[0]['yazar']} ({len(rs)} klip: {', '.join(r['id'] for r in rs)}), "
                         f"{'/'.join(lis)}; {'; '.join(notlar)}"])
        for r in rs:
            kopyalar.append((r["_yol"], KAYIT_DIZINI / "drone" / f"drone_fs-{y}_20261219_{int(r['id']):06d}.wav"))
        print(f"{kullanim:12s} fs-{y:24s} {len(rs):2d} klip {sum(r['_sn'] for r in rs):7.1f} s  {', '.join(notlar)[:70]}")

    kal_toplam = sum(r["_sn"] for y in kal for r in yazarlar[y])
    print(f"\ndrone: {len(dronlar)} klip {toplam / 60:.1f} dk; kalibrasyon {len(kal)} yazar {kal_toplam / 60:.1f} dk; "
          "")
    if not a.yaz:
        return
    for kaynak, hedef in kopyalar:
        hedef.parent.mkdir(parents=True, exist_ok=True)
        if not hedef.exists():
            kopyala(kaynak, hedef)
    taban = a.taban.read_bytes().decode("utf-8")
    sat_sonu = "\r\n" if "\r\n" in taban else "\n"
    import io
    tampon = io.StringIO()
    csv.writer(tampon, lineterminator=sat_sonu).writerows(satirlar)
    a.cikti.write_bytes((taban.rstrip("\r\n") + sat_sonu + tampon.getvalue()).encode("utf-8"))
    print(f"{len(kopyalar)} dosya -> {KAYIT_DIZINI}; oturum listesi -> {a.cikti}")


if __name__ == "__main__":
    main()
