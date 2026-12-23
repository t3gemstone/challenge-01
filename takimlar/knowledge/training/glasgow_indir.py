"""Glasgow "Drone Authentication via Acoustic Fingerprint" setinden (ACSAC 2022, iç mekân, CC BY 4.0,
doi:10.5525/gla.researchdata.1348) seçili kayıtları 16 kHz tek kanala çevirip VERI_DIZINI/kayitlar/ altına yazar
ve eksik oturum satırlarını training/oturumlar.csv'ye ekler (CRLF korunur).

Arşivdeki dosya adı: <klasör>/_UAV_<tarih>_d<N>_hover_<1m|5m>_<NN><pervane>_100%_1_.WAV
* d1-d24, makaledeki 24 drone (gövde + pervane birleşimi). NN = 01-08 gövde, harf pervane takımı (A-H, X, Y)
  olarak okunur; aynı NN'nin bütün kayıtları aynı bölüme gider.
* 1 m ve 5 m dosyaları aynı uçuşun iki mikrofondan eşzamanlı kaydı görünüyor (boylar birebir aynı). Bu yüzden
  bölme fiziksel drone'a göre yapılır, iki mikrofon her zaman aynı bölüme gider:
    drone 01-05 eğitim (yapılandırma başına ilk 2 tarih), 06 kalibrasyon (ilk 2 tarih), 07-08 test (ilk tarih).
* noise/ klasöründeki oda gürültüsü kaydı eğitim negatifi (ortam) olur.
* Oturum: gla-d<NN><pervane>-<tarih>-<1m|5m>; dosya: <sinif>_<oturum>_<tarih>_000000.wav

Arşiv katı (solid) 7z olduğundan Windows'un tar.exe'si (libarchive) ile seçili dosyalar tek geçişte stdout'a
açılır ve liste sırasıyla bölünür; arşiv dışında geçici dosya yazılmaz.

  python training/glasgow_indir.py --arsiv <ACSAC_2022_Drone_Authentication.7z> [--yaz]
"""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from kayitlar import KAYIT_DIZINI, OTURUM_DOSYASI, oturumlari_oku

TAR = r"C:\Windows\System32\tar.exe"
AD = re.compile(r"_UAV_(\d{8})_d(\d+)_hover_(1m|5m)_(\d\d)([A-Z])_")
KAYNAK = "glasgow_ccby"
ATIF = ("Glasgow Drone Authentication via Acoustic Fingerprint (Diao, Zhang 2022), "
        "24 drone gövde-pervane birleşimi, iç mekân, CC BY 4.0, doi:10.5525/gla.researchdata.1348")
BOLUM = {**{n: ("egitim", 2) for n in range(1, 6)}, 6: ("kalibrasyon", 2), 7: ("test", 1), 8: ("test", 1)}


def listele(arsiv):
    cikti = subprocess.run([TAR, "-tvf", str(arsiv)], capture_output=True, check=True).stdout.decode("utf-8", "replace")
    girdiler = []
    for satir in cikti.splitlines():
        p = satir.split()
        if satir.startswith("-") and len(p) >= 9:
            girdiler.append((p[-1], int(p[4])))
    return girdiler


def sec(girdiler):
    gruplar = defaultdict(list)  # (drone, pervane) -> [(tarih, mesafe, ad)]
    secim = {}
    for ad, boy in girdiler:
        if ad.startswith("noise/") and ad.upper().endswith(".WAV"):
            secim[ad] = dict(sinif="ortam", oturum="gla-oda-gurultu", kullanim="egitim", mesafe="", tarih="20220503")
            continue
        m = AD.search(ad)
        if m:
            gruplar[(int(m.group(4)), m.group(5))].append((m.group(1), m.group(3), ad))
    for (no, pervane), liste in sorted(gruplar.items()):
        kullanim, tarih_say = BOLUM[no]
        tarihler = sorted({t for t, _, _ in liste})[:tarih_say]
        for tarih, mesafe, ad in liste:
            if tarih in tarihler:
                secim[ad] = dict(sinif="drone", oturum=f"gla-d{no:02d}{pervane.lower()}-{tarih}-{mesafe}",
                                 kullanim=kullanim, mesafe=mesafe[:-1], tarih=tarih)
    return secim


def tek_kanal_16k(veri):
    sr, x = wavfile.read(io.BytesIO(veri))
    x = x[:, 0] if x.ndim > 1 else x
    x = x.astype(np.float32) / float(2 ** (8 * x.dtype.itemsize - 1)) if x.dtype.kind in "iu" else x.astype(np.float32)
    k = np.gcd(sr, 16000)
    return np.clip(np.round(resample_poly(x, 16000 // k, sr // k) * 32767), -32768, 32767).astype("<i2"), sr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arsiv", type=Path, required=True)
    ap.add_argument("--yaz", action="store_true", help="WAV'ları yaz ve oturumlar.csv'ye ekle")
    a = ap.parse_args()
    girdiler = listele(a.arsiv)
    secim = sec(girdiler)
    say = defaultdict(int)
    for s in secim.values():
        say[(s["sinif"], s["kullanim"])] += 1
    print(f"{len(girdiler)} dosya, {len(secim)} seçildi:", dict(say))
    if not a.yaz:
        return
    sira = [(ad, boy) for ad, boy in girdiler if ad in secim]
    surec = subprocess.Popen([TAR, "-xOf", str(a.arsiv), *[ad for ad, _ in sira]], stdout=subprocess.PIPE)
    for i, (ad, boy) in enumerate(sira):
        veri = surec.stdout.read(boy)
        if len(veri) != boy:
            raise SystemExit(f"Akış kısa kaldı: {ad}")
        s = secim[ad]
        hedef = KAYIT_DIZINI / s["sinif"] / f"{s['sinif']}_{s['oturum']}_{s['tarih']}_000000.wav"
        hedef.parent.mkdir(parents=True, exist_ok=True)
        y, sr = tek_kanal_16k(veri)
        gecici = hedef.with_suffix(".tmp")
        with wave.open(str(gecici), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            w.writeframes(y.tobytes())
        gecici.replace(hedef)
        print(f"{i + 1}/{len(sira)} {hedef.name} {len(y) / 16000:.1f} s (özgün {sr} Hz)", flush=True)
    if surec.wait() != 0:
        raise SystemExit("tar hata verdi")
    mevcut = oturumlari_oku()
    yeni = sorted({(s["sinif"], s["oturum"], s["kullanim"], s["mesafe"]) for s in secim.values()} - set(), key=str)
    satirlar = [f'{sinif},{oturum},{kullanim},{mesafe},oda,{KAYNAK},"{ATIF}"'
                for sinif, oturum, kullanim, mesafe in yeni if (sinif, oturum) not in mevcut]
    if satirlar:
        ham = OTURUM_DOSYASI.read_bytes()
        ek = ("" if ham.endswith(b"\r\n") else "\r\n") + "\r\n".join(satirlar) + "\r\n"
        OTURUM_DOSYASI.write_bytes(ham + ek.encode("utf-8"))
    print(f"oturumlar.csv: {len(satirlar)} satır eklendi")


if __name__ == "__main__":
    main()
