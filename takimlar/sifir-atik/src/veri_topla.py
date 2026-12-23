"""Kartin kamerasiyla veri toplama. Onizleme: http://<kart-ip>:8080

Egitim verisi (repoya konmaz):
  sudo python3 src/veri_topla.py --sinif plastik --adet 70
Test seti (Jurinin kullanacagi veri; EGITIMDEN FARKLI nesnelerle, ayri oturumda cekin):
  sudo python3 src/veri_topla.py --test --sinif plastik --adet 35

Modlar:
  varsayilan : her fotograf icin Enter'a basarsiniz (nesneyi cevirip/degistirip Enter)
  --aralik 1.5 : 1.5 sn'de bir otomatik ceker (nesneyi elinizle degil, tepside dondurun)
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cekirdek import TAKIM_DIZINI, kirpma_kutusu  # noqa: E402
from kamera import kamera_argumanlari, kameradan  # noqa: E402
from onizleme import Onizleme, etiketle  # noqa: E402

VARSAYILAN_SINIFLAR = ["plastik", "cam", "metal", "kagit", "organik", "bos"]
AD_KURALI = re.compile(r"^[a-z0-9_-]+$")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kamera_argumanlari(a)
    a.add_argument("--sinif", required=True, help="Sinif adi (kucuk harf, Turkce karakter yok): plastik, cam, ...")
    a.add_argument("--adet", type=int, default=60, help="Cekilecek fotograf sayisi")
    a.add_argument("--aralik", type=float, default=0.0, help="Otomatik cekim araligi (sn). 0 = Enter ile")
    a.add_argument("--test", action="store_true", help="test-seti/goruntuler/ altina kaydet")
    a.add_argument("--cikti", default=None, help="Kayit kok klasoru (varsayilan: veri/egitim ya da test-seti/goruntuler)")
    a.add_argument("--port", type=int, default=8080)
    args = a.parse_args()

    if not AD_KURALI.match(args.sinif):
        sys.exit("Sinif adinda yalnizca kucuk harf, rakam, tire, alt cizgi olmali (or. kagit, organik)")

    if args.cikti:
        kok = Path(args.cikti)
    elif args.test:
        kok = TAKIM_DIZINI / "test-seti" / "goruntuler"
    else:
        kok = TAKIM_DIZINI / "veri" / "egitim"
    klasor = kok / args.sinif
    klasor.mkdir(parents=True, exist_ok=True)

    if args.test:  # siniflar.txt yoksa olustur, sinif eksikse ekle
        siniflar_yolu = TAKIM_DIZINI / "test-seti" / "siniflar.txt"
        mevcut = siniflar_yolu.read_text(encoding="utf-8").split() if siniflar_yolu.is_file() else []
        if not mevcut:
            mevcut = list(VARSAYILAN_SINIFLAR)
        if args.sinif not in mevcut:
            mevcut.append(args.sinif)
        siniflar_yolu.write_text("\n".join(mevcut) + "\n", encoding="utf-8")

    onek = f"{args.sinif}_{'t' if args.test else 'e'}{time.strftime('%m%d%H%M')}"
    mevcut_sayi = len(list(klasor.glob("*.jpg")))
    kamera = kameradan(args)
    onizleme = Onizleme(args.port)
    print(f"Kayit klasoru: {klasor}  (su an {mevcut_sayi} fotograf var)")
    print("Kamera isiniyor...")
    kamera.kare()
    time.sleep(1.5)

    import threading

    bitti = threading.Event()

    def onizleme_dongusu():
        while not bitti.is_set():
            kare = kamera.kare()
            g = Image.fromarray(kare)
            kutu = kirpma_kutusu(g.width, g.height)
            onizleme.guncelle(etiketle(g, [f"SINIF: {args.sinif}  {sayac[0]}/{args.adet}",
                                           "Yesil kare = modelin gordugu alan"], kutu),
                              {"metin": f"{args.sinif}: {sayac[0]}/{args.adet}"})
            time.sleep(0.07)

    sayac = [0]
    threading.Thread(target=onizleme_dongusu, daemon=True).start()
    try:
        while sayac[0] < args.adet:
            if args.aralik > 0:
                time.sleep(args.aralik)
            else:
                girdi = input(f"[{sayac[0] + 1}/{args.adet}] Nesneyi yerlestirin, Enter = cek, q = cik: ")
                if girdi.strip().lower() == "q":
                    break
            kare = kamera.kare()
            yol = klasor / f"{onek}_{sayac[0] + 1:03d}.jpg"
            Image.fromarray(kare).save(yol, quality=92)
            sayac[0] += 1
            print(f"  kaydedildi: {yol.name}")
    except KeyboardInterrupt:
        pass
    finally:
        bitti.set()
        kamera.kapat()
    print(f"Bitti: {sayac[0]} fotograf -> {klasor}")


if __name__ == "__main__":
    main()
