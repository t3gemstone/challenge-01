"""Kielce UAV dataset'ten (Zenodo 15190811, CC BY 4.0) konum başına bir OLYMPUSLS11 kaydını,
zip'lerin tamamını indirmeden alır ve VERI_DIZINI/kayitlar/drone/ altına yazar.

* Adında `sekwencja` geçen dosyalar operatörün sesli komut dizileridir; konuşma içerdiği için alınmaz.
* Oturum adı `kie-dXX-hAyB` (drone, yükseklik, yatay uzaklık), `oturumlar.csv` ile aynıdır.
  Kullanım drone'a göre: D1-D11 eğitim, D12-D13 kalibrasyon, D14-D17 (Łapalice) test.
* Ses 16 kHz tek kanala (ilk kanal) çevrilir.

  python training/kielce_indir.py [--konum-basi 1] [--drone 1-17]
"""
from __future__ import annotations

import argparse
import io
import re
import struct
import time
import wave
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from fsd50k_indir import aralik, boyut
from kayitlar import KAYIT_DIZINI, oturumlari_oku

ZIPLER = ["X4_D1_MATRICE300", "X4_D2_MAVIC3", "X4_D3_MavicAir2S", "X4_D4_MavicAir2", "X4_D5_MavicMini2",
          "X4_D6_Mavic2Pro", "X4_D7_Mavic2Pro", "X4_D8_Mavic3", "X4_D9_Phantom4", "X4_D10_Mavic2Zoom",
          "X4_D11_MavicMini2", "X6_D12_YuneecH520", "X6_D13_YuneecH520ERTK", "X6_D14_S900", "X6_D15_X6D",
          "X6_D16_Y6", "X4_D17_Phantom4"]
URL = "https://zenodo.org/records/15190811/files/{}.zip?download=1"
SAHA_TARIH = {**{d: "20230315" for d in (1, 2)}, **{d: "20230415" for d in (3, 4, 5, 6)},
              **{d: "20230416" for d in range(7, 14)}, **{d: "20230418" for d in range(14, 18)}}
KONUM = re.compile(r"_(\d+)m_(\d+)m_\d+_(\d+)\.wav$", re.I)


def tekrar(f, *a):
    for i in range(8):
        try:
            return f(*a)
        except Exception as hata:  # noqa: BLE001
            son = hata
            time.sleep(10 + 10 * i)
    raise RuntimeError(son)


def merkez(url):
    n = tekrar(boyut, url)
    son = tekrar(aralik, url, max(0, n - 65536), n - 1)
    i = son.rfind(b"PK\x05\x06")
    _, _, _, _, _, cd_boy, cd_yer, _ = struct.unpack("<IHHHHIIH", son[i:i + 22])
    cd = tekrar(aralik, url, cd_yer, cd_yer + cd_boy - 1)
    girdiler, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        v = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        ad = cd[p + 46:p + 46 + v[10]].decode("utf-8", "replace")
        girdiler.append(dict(ad=ad, yontem=v[4], crc=v[7], sk=v[8], ac=v[9], yerel=v[16]))
        p += 46 + v[10] + v[11] + v[12]
    return girdiler


def indir(url, g):
    ham = tekrar(aralik, url, g["yerel"], g["yerel"] + 30 + 1024 + g["sk"] - 1)
    ad_u, ek_u = struct.unpack("<HH", ham[26:30])
    ham = ham[30 + ad_u + ek_u:30 + ad_u + ek_u + g["sk"]]
    veri = ham if g["yontem"] == 0 else zlib.decompress(ham, -15)
    if zlib.crc32(veri) & 0xFFFFFFFF != g["crc"]:
        raise RuntimeError("CRC uyuşmuyor")
    sr, x = wavfile.read(io.BytesIO(veri))
    x = x[:, 0] if x.ndim > 1 else x
    x = x.astype(np.float32) / float(2 ** (8 * x.dtype.itemsize - 1)) if x.dtype.kind in "iu" else x
    k = np.gcd(sr, 16000)
    return np.clip(np.round(resample_poly(x, 16000 // k, sr // k) * 32767), -32768, 32767).astype("<i2")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--konum-basi", type=int, default=1, help="her konumdan alınacak kayıt sayısı")
    ap.add_argument("--drone", default="1-17")
    ap.add_argument("--isci", type=int, default=2)
    a = ap.parse_args()
    bas, son = map(int, a.drone.split("-"))
    atama = oturumlari_oku()
    hedef = KAYIT_DIZINI / "drone"
    hedef.mkdir(parents=True, exist_ok=True)
    isler = []
    for zad in ZIPLER:
        d = int(re.search(r"_D(\d+)_", zad).group(1))
        if not bas <= d <= son:
            continue
        url = URL.format(zad)
        secim = {}
        for g in merkez(url):
            dosya = g["ad"].rsplit("/", 1)[-1]
            m = KONUM.search(dosya)
            if "OLYMPUS" not in g["ad"].upper() or not m or "sekwencja" in dosya.lower():
                continue
            oturum = f"kie-d{d:02d}-h{m.group(1)}y{m.group(2)}"
            if ("drone", oturum) not in atama:
                continue
            secim.setdefault(oturum, []).append((int(m.group(3)), g))
        for oturum, liste in secim.items():
            for no, g in sorted(liste, key=lambda t: t[0])[:a.konum_basi]:
                yol = hedef / f"drone_{oturum}_{SAHA_TARIH[d]}_{no:06d}.wav"
                if not yol.exists():
                    isler.append((url, g, yol, atama[("drone", oturum)]["kullanim"]))
        print(f"D{d}: {len(secim)} konum", flush=True)

    def yaz(is_):
        url, g, yol, _ = is_
        y = indir(url, g)
        gecici = yol.with_suffix(".tmp")
        with wave.open(str(gecici), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            w.writeframes(y.tobytes())
        gecici.replace(yol)
        return yol.name, len(y) / 16000

    with ThreadPoolExecutor(a.isci) as h:
        for i, (ad, sure) in enumerate(h.map(yaz, isler)):
            if i % 10 == 0:
                print(f"{i + 1}/{len(isler)} {ad} {sure:.1f} s", flush=True)
    print("Bitti:", len(isler), "kayıt")


if __name__ == "__main__":
    main()
