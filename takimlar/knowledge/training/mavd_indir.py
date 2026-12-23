"""MAVD-traffic (Montevideo, Zinemanas, Cancela, Rocamora 2019; CC BY 4.0; Zenodo 3338727) ses dosyalarını
zip'leri bütün indirmeden alır, 16 kHz tek kanala (ilk kanal) çevirir.

Bölme KAYIT GÜNÜNE göredir. MAVD'nin kendi train/validate bölmesi aynı sürekli kaydın parçalarını iki tarafa
ayırıyor (ör. rivera1015_00 validate, rivera1015_02 train); bu yüzden kullanılmaz:
* Rivera 23 Eylül ve 15 Ekim (train + validate parçaları) -> eğitim: --egitim-dizini altına WAV, ek_negatif.py
* Rivera 22 Eylül ve 16 Ekim (train + validate parçaları) -> kayitlar/trafik/, oturumlar.csv kalibrasyon
* audio_test (Acevedo, Magallanes, Templete; eğitimde olmayan konumlar) -> kayitlar/trafik/, oturumlar.csv test

Oturum: mavd-<konum><aagg>-<parça>. Dosya tarihi olarak veri setinin yayın tarihi (20190717) kullanılır.
FLAC çözümü için ffmpeg gerekir (PATH'te ya da imageio-ffmpeg paketi).

  python training/mavd_indir.py --egitim-dizini <VERI>/ham-mavd [--yaz]
"""
from __future__ import annotations

import argparse
import re
import shutil
import struct
import subprocess
import wave
import zlib
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from fsd50k_indir import aralik
from kayitlar import KAYIT_DIZINI, OTURUM_DOSYASI, oturumlari_oku
from kielce_indir import merkez, tekrar

URL = "https://zenodo.org/records/3338727/files/audio_{}.zip?download=1"
KALIBRASYON_GUNU = {"rivera0922", "rivera1016"}
KAYNAK = "mavd_ccby"
ATIF = ("MAVD-traffic, Zinemanas, Cancela, Rocamora (2019), Montevideo trafik sesi, SONY PCM-D50, CC BY 4.0, "
        "doi:10.5281/zenodo.3338727")
TARIH = "20190717"


def ffmpeg():
    yol = shutil.which("ffmpeg")
    if yol:
        return yol
    import imageio_ffmpeg  # PATH'te ffmpeg yoksa pip paketinin getirdiği ikili
    return imageio_ffmpeg.get_ffmpeg_exe()


def coz(flac: bytes) -> np.ndarray:
    """FLAC -> ilk kanal float32 -> 16 kHz int16. Örnekleme hızı FLAC STREAMINFO bloğundan okunur."""
    if flac[:4] != b"fLaC":
        raise SystemExit("FLAC değil")
    sr = (flac[18] << 12) | (flac[19] << 4) | (flac[20] >> 4)
    ham = subprocess.run([ffmpeg(), "-v", "error", "-i", "pipe:0", "-af", "pan=mono|c0=c0", "-f", "f32le", "pipe:1"],
                         input=flac, capture_output=True, check=True).stdout
    x = np.frombuffer(ham, dtype="<f4")
    k = np.gcd(sr, 16000)
    return np.clip(np.round(resample_poly(x, 16000 // k, sr // k) * 32767), -32768, 32767).astype("<i2")


def wav_yaz(yol, y):
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(".tmp")
    with wave.open(str(gecici), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        w.writeframes(y.tobytes())
    gecici.replace(yol)


def satir_ekle(oturum, kullanim, mevcut):
    """Oturum satırını hemen ekler (CRLF korunur); indirme yarıda kesilse de yazılan kayıtlar atanmış olur."""
    if ("trafik", oturum) in mevcut:
        return 0
    ham = OTURUM_DOSYASI.read_bytes()
    ek = ("" if ham.endswith(b"\r\n") else "\r\n") + f'trafik,{oturum},{kullanim},,dis,{KAYNAK},"{ATIF}"\r\n'
    OTURUM_DOSYASI.write_bytes(ham + ek.encode("utf-8"))
    mevcut[("trafik", oturum)] = {"kullanim": kullanim}
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--egitim-dizini", type=Path, required=True)
    ap.add_argument("--bolum", default="train,validate,test", help="virgülle: train, validate, test")
    ap.add_argument("--yaz", action="store_true")
    a = ap.parse_args()
    mevcut = oturumlari_oku()
    eklenen = 0
    for bolum in a.bolum.split(","):
        url = URL.format(bolum)
        for g in tekrar(merkez, url):
            m = re.search(r"([a-z]+)(\d{4})_(\d\d)\.flac$", g["ad"])
            if not m:
                continue
            oturum = f"mavd-{m.group(1)}{m.group(2)}-{m.group(3)}"
            kullanim = ("test" if bolum == "test" else
                        "kalibrasyon" if m.group(1) + m.group(2) in KALIBRASYON_GUNU else "egitim")
            if mevcut.get(("trafik", oturum), {}).get("kullanim") == "haric":
                continue  # oturumlar.csv'de dışarıda bırakılmış (ör. v4'te indirilemeyen rivera1016_01)
            if kullanim == "egitim":
                yol = a.egitim_dizini / f"{oturum}.wav"
            else:
                yol = KAYIT_DIZINI / "trafik" / f"trafik_{oturum}_{TARIH}_000000.wav"
            if not a.yaz:
                print(bolum, oturum, kullanim, g["ac"])
                continue
            if not yol.exists():
                ham = tekrar(aralik, url, g["yerel"], g["yerel"] + 30 + 1024 + g["sk"] - 1)
                ad_u, ek_u = struct.unpack("<HH", ham[26:30])
                ham = ham[30 + ad_u + ek_u:30 + ad_u + ek_u + g["sk"]]
                veri = ham if g["yontem"] == 0 else zlib.decompress(ham, -15)
                if zlib.crc32(veri) & 0xFFFFFFFF != g["crc"]:
                    raise SystemExit(f"CRC uyuşmuyor: {g['ad']}")
                y = coz(veri)
                wav_yaz(yol, y)
                print(f"{yol.name} {len(y) / 16000:.1f} s", flush=True)
            if kullanim != "egitim":
                eklenen += satir_ekle(oturum, kullanim, mevcut)
    print(f"oturumlar.csv: {eklenen} satır eklendi")


if __name__ == "__main__":
    main()
