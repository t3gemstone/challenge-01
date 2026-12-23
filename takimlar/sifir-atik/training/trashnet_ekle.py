#!/usr/bin/env python3
"""TrashNet fotograflarini egitim verisine ekler (cesitlilik icin; test setine dokunmaz).

TrashNet: Gary Thung & Mindy Yang, Stanford CS229 (2017), MIT lisansi.
Kaynak: github.com/garythung/trashnet  -  dosya: huggingface.co/datasets/garythung/trashnet
Beyaz zemin uzerinde tek nesne; 2527 fotograf (cardboard, glass, metal, paper, plastic, trash).

  python3 training/trashnet_ekle.py              # sinif basina 100 fotograf ekle
  python3 training/trashnet_ekle.py --adet 200   # daha fazla
  python3 training/trashnet_ekle.py --sil        # eklenenleri geri al

Eslestirme: plastic->plastik, glass->cam, metal->metal, paper+cardboard->kagit.
'trash' (karisik) kullanilmaz; organik ve bos siniflari yalnizca kendi fotograflarimizdir.
Eklenen dosyalar veri/egitim/<sinif>/tn_*.jpg adiyla yazilir; zip veri/.trashnet/ altinda saklanir
(veri/ .gitignore'da oldugu icin repoya girmez).
"""

from __future__ import annotations

import argparse
import random
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "egitim"
ZIP = KOK / "veri" / ".trashnet" / "dataset-resized.zip"
URL = "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
ESLEME = {"plastic": "plastik", "glass": "cam", "metal": "metal", "paper": "kagit", "cardboard": "kagit"}
TOHUM = 42


def indir():
    if ZIP.is_file() and zipfile.is_zipfile(ZIP):
        print(f"Zip zaten var: {ZIP}")
        return
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    gecici = ZIP.with_suffix(".part")
    print(f"Indiriliyor (~43 MB): {URL}")
    with urllib.request.urlopen(URL, timeout=60) as yanit, open(gecici, "wb") as f:
        toplam = int(yanit.headers.get("Content-Length") or 0)
        alinan = 0
        while True:
            parca = yanit.read(1 << 20)
            if not parca:
                break
            f.write(parca)
            alinan += len(parca)
            if toplam:
                print(f"\r  {alinan >> 20}/{toplam >> 20} MB", end="", flush=True)
    print()
    if not zipfile.is_zipfile(gecici):
        gecici.unlink(missing_ok=True)
        sys.exit("Indirilen dosya zip degil. Internet baglantisini kontrol edip tekrar deneyin.")
    gecici.rename(ZIP)


def sil():
    n = 0
    for yol in VERI.glob("*/tn_*.jpg"):
        yol.unlink()
        n += 1
    print(f"{n} TrashNet fotografi silindi.")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--adet", type=int, default=100, help="Hedef sinif basina eklenecek fotograf (varsayilan 100)")
    a.add_argument("--sil", action="store_true", help="Daha once eklenen tn_* fotograflarini sil")
    args = a.parse_args()

    if args.sil:
        sil()
        return
    if not VERI.is_dir():
        sys.exit(f"{VERI} yok. Once kendi egitim fotograflarinizi cekin.")

    indir()
    kaynaklar: dict[str, list[str]] = {}
    with zipfile.ZipFile(ZIP) as z:
        for ad in z.namelist():
            p = PurePosixPath(ad)
            if "__MACOSX" in p.parts or p.name.startswith("._") or p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            if len(p.parts) >= 2 and p.parts[-2] in ESLEME:
                kaynaklar.setdefault(p.parts[-2], []).append(ad)
        if not kaynaklar:
            sys.exit("Zip icinde beklenen klasorler (plastic, glass, metal, paper, cardboard) bulunamadi.")

        sil()  # tekrar calistirilinca cift eklenmesin
        rng = random.Random(TOHUM)
        hedefler: dict[str, list[str]] = {}
        for kaynak, hedef in ESLEME.items():
            hedefler.setdefault(hedef, []).append(kaynak)
        for hedef, kaynak_listesi in hedefler.items():
            pay = max(1, args.adet // len(kaynak_listesi))
            (VERI / hedef).mkdir(parents=True, exist_ok=True)
            yazilan = 0
            for kaynak in kaynak_listesi:
                adlar = sorted(kaynaklar.get(kaynak, []))
                rng.shuffle(adlar)
                for ad in adlar[:pay]:
                    hedef_yol = VERI / hedef / f"tn_{PurePosixPath(ad).stem}.jpg"
                    hedef_yol.write_bytes(z.read(ad))
                    yazilan += 1
            print(f"  {hedef:<8} +{yazilan} TrashNet fotografi  ({' + '.join(kaynak_listesi)})")

    print("\nSinif basina toplam egitim fotografi:")
    for d in sorted(VERI.iterdir()):
        if d.is_dir():
            tum = len(list(d.glob("*.jpg")))
            tn = len(list(d.glob("tn_*.jpg")))
            print(f"  {d.name:<8} {tum}  (kendi: {tum - tn}, TrashNet: {tn})")
    print("\nSimdi: python3 training/ozellik_cikar.py && python3 training/egit.py")


if __name__ == "__main__":
    main()
