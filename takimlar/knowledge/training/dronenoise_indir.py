"""DroneNoise Database'den (Ramos-Romero vd., Salford, figshare 22133411, CC BY 4.0) seçili kayıtları alır,
drone'un duyulduğu bölüme kırpar ve kayıt havuzuna + oturumlar.csv'ye ekler.

Kayıtlar: Edzell (İskoçya), 17 Ağustos 2022, yerdeki 9 mikrofon (M1..M9), 10 m yükseklik.
  Drone: 3p (DJI Mini 3 Pro, 249 g), Fp (FPV), M3 (Mavic 3), Yn (Yuneec). İşlem: F15 (15 m/s geçiş), H00 (askıda).

* Mikrofon: dizinin iki ucu ve ortası (M1, M5, M9) alınır. Aynı uçuşun mikrofonları aynı oturumdadır.
* Geçişlerde drone yalnız yakındayken duyulur. Uçak gürültüsü ölçümündeki gibi tepe seviyesinin 10 dB altına
  kadar olan kesintisiz bölüm alınır (0,5 s çerçeve, 100 Hz-8 kHz bant enerjisi). Askıda kayıtlar tamdır.
* Ayrım drone tipine göre: 3p (en küçük drone) yalnız testte; Fp, M3, Yn'nin 3. olayı kalibrasyonda, kalanı eğitimde.

  python training/dronenoise_indir.py [--mikrofon 1,5,9]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import time
import urllib.request
import wave

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

from kayitlar import KAYIT_DIZINI, OTURUM_DOSYASI, oturumlari_oku

LISTE = "https://api.figshare.com/v2/articles/22133411/files?page_size=500"
AD = re.compile(r"Ed_(3p|Fp|M3|Yn)_10_(F15|H00)_([NY])_(\w)_(\w+?)_ev(\d)_M(\d)\.wav")
TARIH = "20220817"
ACIKLAMA = ("DroneNoise Database, Ramos-Romero, Green, Asensio, Torija (Salford, EPSRC), Edzell 17.08.2022, "
            "CC BY 4.0, doi:10.17866/rd.salford.22133411.v3")


def indir(url):
    for i in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as f:
                return f.read()
        except Exception as hata:  # noqa: BLE001
            son = hata
            time.sleep(5 + 5 * i)
    raise RuntimeError(son)


def kirp(x, sr, gecis):
    """10 dB-aşağı bölüm (geçiş) ya da tamamı (askıda). Döndürür: başlangıç, bitiş örneği."""
    if not gecis:
        return 0, len(x)
    sos = butter(4, [100, 8000], btype="band", fs=sr, output="sos")
    y = sosfiltfilt(sos, x)
    n = sr // 2
    e = 10 * np.log10(np.array([np.mean(y[i:i + n] ** 2) for i in range(0, len(y) - n + 1, n)]) + 1e-12)
    t = int(np.argmax(e))
    a = b = t
    while a > 0 and e[a - 1] >= e[t] - 10:
        a -= 1
    while b < len(e) - 1 and e[b + 1] >= e[t] - 10:
        b += 1
    return a * n, (b + 1) * n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mikrofon", default="1,5,9")
    a = ap.parse_args()
    mik = {int(m) for m in a.mikrofon.split(",")}
    dosyalar = json.loads(indir(LISTE))
    atama = oturumlari_oku()
    satirlar, ozet = [], []
    hedef = KAYIT_DIZINI / "drone"
    hedef.mkdir(parents=True, exist_ok=True)
    for f in sorted(dosyalar, key=lambda d: d["name"]):
        m = AD.fullmatch(f["name"])
        if not m or int(m.group(7)) not in mik:
            continue
        drone, islem, yuk, yon, _, olay, mikr = m.groups()
        oturum = f"dn-{drone.lower()}-{islem.lower()}-{yuk.lower()}{yon.lower()}-ev{olay}"
        kullanim = "test" if drone == "3p" else ("kalibrasyon" if olay == "3" else "egitim")
        yol = hedef / f"drone_{oturum}_{TARIH}_{int(mikr):06d}.wav"
        if not yol.exists():
            sr, x = wavfile.read(io.BytesIO(indir(f["download_url"])))
            x = x[:, 0] if x.ndim > 1 else x
            x = x.astype(np.float32) / float(2 ** (8 * x.dtype.itemsize - 1)) if x.dtype.kind in "iu" else x
            bas, son = kirp(x, sr, islem == "F15")
            g = np.gcd(sr, 16000)
            y = resample_poly(x[bas:son], 16000 // g, sr // g)
            y = np.clip(np.round(y * 32767), -32768, 32767).astype("<i2")
            gecici = yol.with_suffix(".tmp")
            with wave.open(str(gecici), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                w.writeframes(y.tobytes())
            gecici.replace(yol)
            ozet.append((f["name"], round(len(x) / sr, 1), round((son - bas) / sr, 1)))
        if ("drone", oturum) not in atama and oturum not in {s[1] for s in satirlar}:
            satirlar.append(["drone", oturum, kullanim, "", "dis_edzell", "dronenoise_ccby",
                             f"{ACIKLAMA}; {drone} {islem} olay {olay}"])
    with OTURUM_DOSYASI.open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(satirlar)
    for s in ozet:
        print(*s)
    print(f"{len(ozet)} dosya yazıldı, {len(satirlar)} oturum eklendi")


if __name__ == "__main__":
    main()
