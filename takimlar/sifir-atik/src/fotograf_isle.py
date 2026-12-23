"""Fotograflar uzerinden atik siniflandirma (kart uzerinde, hizlandiriciyla).

  sudo python3 src/fotograf_isle.py --cek                       # kameradan cek: Enter = cek + siniflandir, q = cik
  sudo python3 src/fotograf_isle.py --goruntu kupa.jpg sise.jpg  # var olan fotograflar
  sudo python3 src/fotograf_isle.py --klasor veri/egitim/plastik # klasordeki tum fotograflar
                                                                 # (klasor adi bir sinifsa dogruluk da yazilir)

Her fotograf icin tahmin ekrana yazilir; etiketli kopyalari ve sonuc.csv --cikti klasorune kaydedilir
(varsayilan: cikti/fotograf). --cek kipinde canli onizleme: http://t3-gem-o1.local:8080

Siniflandirici (model/siniflandirici.npz) henuz egitilmediyse omurganin ImageNet ilk 5 tahmini gosterilir;
bu, kameranin ve on islemenin dogru calistigini kontrol etmeye yarar.
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cekirdek import (TAKIM_DIZINI, VARSAYILAN_OMURGA, VARSAYILAN_SINIFLANDIRICI, Omurga,  # noqa: E402
                      Siniflandirici, goruntu_ac, kirpma_kutusu, ozellik_donustur)
from onizleme import etiketle  # noqa: E402

RENK = {"plastik": (255, 210, 0), "cam": (0, 200, 90), "metal": (200, 200, 200), "kagit": (60, 140, 255),
        "organik": (170, 110, 60), "bos": (150, 150, 150)}
UZANTI = (".jpg", ".jpeg", ".png")


def imagenet_adlari():
    try:
        from tanilama import IMAGENET
        return IMAGENET
    except Exception:
        return {}


class Isleyici:
    def __init__(self, args):
        self.omurga = Omurga(args.omurga, args.saglayici)
        self.sf = None
        try:
            self.sf = Siniflandirici(args.siniflandirici)
        except FileNotFoundError:
            print("! Siniflandirici yok (model/siniflandirici.npz). Once veri toplayip egitin:\n"
                  "    python3 training/ozellik_cikar.py && python3 training/egit.py\n"
                  "  Simdilik omurganin ImageNet tahminleri gosterilecek (kamera / on isleme kontrolu).")
        self.imagenet = imagenet_adlari()
        print(f"Omurga: {'TIDL hizlandirici' if self.omurga.tidl_aktif else 'CPU'} | "
              f"{'Siniflar: ' + ', '.join(self.sf.siniflar) if self.sf else 'ImageNet kipi'}")

    def isle(self, g: Image.Image):
        t0 = time.perf_counter()
        if self.sf:
            ozellik = self.omurga.ozellik(g, self.sf.on_isleme if self.sf.on_isleme != "auto" else None)
            sinif, guven, p = self.sf.tahmin(ozellik)
            ms = (time.perf_counter() - t0) * 1000
            sira = np.argsort(-p)[:3]
            ilk3 = [(self.sf.siniflar[i], float(p[i])) for i in sira]
            satirlar = [f"{sinif.upper()}  %{guven * 100:.0f}",
                        "  ".join(f"{a} %{b * 100:.0f}" for a, b in ilk3[1:]), f"{ms:.0f} ms"]
            return dict(sinif=sinif, guven=guven, ilk3=ilk3, ms=ms, satirlar=satirlar, renk=RENK.get(sinif, (0, 200, 80)))
        cikti = self.omurga.ham_cikti(self.omurga.tensore_cevir(g))
        ms = (time.perf_counter() - t0) * 1000
        kaydir = 1 if cikti.size == 1001 else 0
        x = cikti - cikti.max(); p = np.exp(x) / np.exp(x).sum()
        sira = np.argsort(-cikti)[:5]
        ilk = [(f"{int(i) - kaydir}:{self.imagenet.get(int(i) - kaydir, '?')}", float(p[i])) for i in sira]
        satirlar = [f"ImageNet: {ilk[0][0]} %{ilk[0][1] * 100:.0f}", f"{ms:.0f} ms (siniflandirici egitilmedi)"]
        return dict(sinif=ilk[0][0], guven=ilk[0][1], ilk3=ilk[:3], ms=ms, satirlar=satirlar, renk=(0, 200, 80))


def yaz(ad, s):
    ek = "  |  ".join(f"{a} %{b * 100:.0f}" for a, b in s["ilk3"])
    print(f"{ad:32s} -> {str(s['sinif']).upper():10s} %{s['guven'] * 100:5.1f}   ({ek})  {s['ms']:.0f} ms")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--goruntu", nargs="+", default=[])
    a.add_argument("--klasor", default=None)
    a.add_argument("--cek", action="store_true", help="Kameradan fotograf cekerek isle")
    a.add_argument("--cikti", default=str(TAKIM_DIZINI / "cikti" / "fotograf"))
    a.add_argument("--omurga", default=str(VARSAYILAN_OMURGA))
    a.add_argument("--siniflandirici", default=str(VARSAYILAN_SINIFLANDIRICI))
    a.add_argument("--saglayici", choices=["tidl", "cpu"], default="tidl")
    a.add_argument("--port", type=int, default=8080)
    from kamera import kamera_argumanlari, kameradan
    kamera_argumanlari(a)
    args = a.parse_args()
    if not (args.goruntu or args.klasor or args.cek):
        a.error("--goruntu, --klasor ya da --cek verin")

    cikti = Path(args.cikti); cikti.mkdir(parents=True, exist_ok=True)
    isleyici = Isleyici(args)
    csv_yol = cikti / "sonuc.csv"
    yeni = not csv_yol.is_file()
    f = open(csv_yol, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if yeni:
        w.writerow(["zaman", "kaynak", "tahmin", "guven", "ikinci", "ucuncu", "sure_ms"])

    def kaydet(ad, g, s):
        etiketle(g, s["satirlar"], kirpma_kutusu(g.width, g.height), s["renk"]).save(cikti / f"{Path(ad).stem}_sonuc.jpg", quality=90)
        ikinci = s["ilk3"][1][0] if len(s["ilk3"]) > 1 else ""
        ucuncu = s["ilk3"][2][0] if len(s["ilk3"]) > 2 else ""
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), ad, s["sinif"], f"{s['guven']:.3f}", ikinci, ucuncu, f"{s['ms']:.1f}"])
        f.flush()

    # --- dosyalar
    dosyalar = [Path(x) for x in args.goruntu]
    beklenen = None
    if args.klasor:
        k = Path(args.klasor)
        dosyalar += sorted(p for p in k.rglob("*") if p.suffix.lower() in UZANTI)
        if isleyici.sf and k.name in isleyici.sf.siniflar:
            beklenen = k.name
    dogru = 0
    for yol in dosyalar:
        g = goruntu_ac(yol)
        s = isleyici.isle(g)
        yaz(yol.name, s)
        kaydet(yol.name, g, s)
        dogru += int(beklenen is not None and s["sinif"] == beklenen)
    if dosyalar:
        print(f"\n{len(dosyalar)} fotograf islendi. Etiketli kopyalar ve sonuc.csv: {cikti}")
        if beklenen:
            print(f"Klasor sinifi '{beklenen}': {dogru}/{len(dosyalar)} dogru (%{100 * dogru / len(dosyalar):.0f})")

    # --- kameradan cekim
    if args.cek:
        from onizleme import Onizleme
        kamera = kameradan(args)
        onizleme = Onizleme(args.port)
        son = {"satirlar": ["Enter = cek ve siniflandir"], "renk": (0, 200, 80)}
        bitti = threading.Event()

        def dongu():
            while not bitti.is_set():
                g = Image.fromarray(kamera.kare())
                onizleme.guncelle(etiketle(g, son["satirlar"], kirpma_kutusu(g.width, g.height), son["renk"]),
                                  {"metin": son["satirlar"][0]})
                time.sleep(0.08)

        print(f"Kamera isiniyor... onizleme: http://t3-gem-o1.local:{args.port}")
        kamera.kare(); time.sleep(1.5)
        threading.Thread(target=dongu, daemon=True).start()
        n = 0
        try:
            while True:
                if input("Atigi yesil karenin icine koyun. Enter = cek, q = cik: ").strip().lower() == "q":
                    break
                g = Image.fromarray(kamera.kare())
                n += 1
                ad = f"cekim_{time.strftime('%H%M%S')}_{n:02d}.jpg"
                g.save(cikti / ad, quality=92)
                s = isleyici.isle(g)
                son.update(satirlar=s["satirlar"], renk=s["renk"])
                yaz(ad, s)
                kaydet(ad, g, s)
        except (KeyboardInterrupt, EOFError):
            pass
        finally:
            bitti.set()
            kamera.kapat()
        print(f"{n} fotograf islendi -> {cikti}")
    f.close()


if __name__ == "__main__":
    main()
