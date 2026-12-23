"""Kamera okuma: gst-launch-1.0 alt sureci ile ham RGB kareler (PyGObject gerektirmez).

Desteklenen kaynaklar:
  --kamera imx708   Raspberry Pi Camera Module 3 (topluluk surucusu: github.com/muozka/gemstone-o1-imx708,
                    1536x864 @60, TI ISP: tiovxisp). Once o deponun kur.sh betigi kurulmus olmali.
  --kamera imx219   Raspberry Pi Camera v2 (TI ISP: tiovxisp). Once: sudo /usr/local/bin/gem-camera-setup
  --kamera usb      USB webcam (varsayilan; v4l2src, ham YUYV). Aygit /dev/v4l/by-id'den kendiliginden bulunur
  --kamera usb-mjpeg USB webcam (MJPEG akisi, 720p'de genelde daha yuksek FPS)
  --cozunurluk 1280x720  kare boyutu (varsayilan 720p)
  --kamera dosya:<klasor>  Klasordeki jpg'leri sirayla okur (kamera olmadan deneme)
  --gst "<boru hatti>"     Kendi GStreamer boru hattiniz (sonuna RGB + fdsink eklenir)

Tek basina deneme (USB kamera, 720p):
  sudo python3 src/kamera.py --kaydet deneme.jpg
  sudo python3 src/kamera.py --kamera usb-mjpeg --kaydet deneme.jpg   # MJPEG ile
"""

from __future__ import annotations

import argparse
import glob
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

GENISLIK, YUKSEKLIK = 1280, 720   # varsayilan 720p (--cozunurluk ile degisir)


def usb_kamera_bul(no: int = 0) -> str:
    """USB kamerayi /dev/v4l/by-id uzerinden bulur (kartin kendi /dev/video0-1 aygitlari video kod cozucudur)."""
    adaylar = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
    if adaylar:
        return adaylar[min(no, len(adaylar) - 1)]
    return f"/dev/video{no}"


def boru_hatti(kamera: str, no: int = 0, aygit: str | None = None, genislik=GENISLIK, yukseklik=YUKSEKLIK) -> str:
    """Kamera turune gore gst-launch boru hattini (RGB'ye kadar) uretir."""
    cikis = f"videoconvert ! videoscale ! video/x-raw,format=RGB,width={genislik},height={yukseklik}"
    if kamera == "imx219":
        dev = aygit or f"/dev/video-imx219-cam{no}"
        sub = f"/dev/v4l-imx219-subdev{no}"
        return (
            f"v4l2src device={dev} io-mode=5 ! queue leaky=2 ! "
            "video/x-bayer,width=1920,height=1080,format=rggb ! "
            f"tiovxisp sink_0::device={sub} sensor-name=SENSOR_SONY_IMX219_RPI "
            "dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss.bin "
            "sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a.bin format-msb=7 ! "
            "video/x-raw,format=NV12 ! "
            f"tiovxmultiscaler ! video/x-raw,format=NV12,width={genislik},height={yukseklik} ! "
            "videoconvert ! video/x-raw,format=RGB"
        )
    if kamera == "imx708":
        # Boru hatti: github.com/muozka/gemstone-o1-imx708 README'sindeki ISP komutu + olcekleme
        dev = aygit or f"/dev/video-imx708-cam{no}"
        sub = f"/dev/v4l-imx708-subdev{no}"
        return (
            f"v4l2src device={dev} io-mode=dmabuf-import ! queue leaky=2 ! "
            "video/x-bayer,width=1536,height=864,format=rggb10,framerate=60/1 ! "
            "tiovxisp sensor-name=imx708 dcc-isp-file=/opt/imaging/imx708/linear/dcc_viss.bin format-msb=9 "
            f"sink_0::dcc-2a-file=/opt/imaging/imx708/linear/dcc_2a.bin sink_0::device={sub} ! "
            "video/x-raw,format=NV12 ! "
            f"tiovxmultiscaler ! video/x-raw,format=NV12,width={genislik},height={yukseklik} ! "
            "videoconvert ! video/x-raw,format=RGB"
        )
    if kamera == "usb":
        dev = aygit or usb_kamera_bul(no)
        return f"v4l2src device={dev} ! video/x-raw,width={genislik},height={yukseklik} ! {cikis}"
    if kamera == "usb-mjpeg":
        dev = aygit or usb_kamera_bul(no)
        return f"v4l2src device={dev} ! image/jpeg,width={genislik},height={yukseklik} ! jpegdec ! {cikis}"
    raise ValueError(f"Bilinmeyen kamera turu: {kamera}")


class Kamera:
    """En son kareyi arka planda okuyan kamera. kare() -> (H, W, 3) uint8 RGB."""

    def __init__(self, kamera: str = "imx708", no: int = 0, aygit: str | None = None, gst: str | None = None,
                 genislik=GENISLIK, yukseklik=YUKSEKLIK):
        self.genislik, self.yukseklik = genislik, yukseklik
        self.son = None
        self.sayac = 0
        self.calisiyor = True
        self.hata = None
        self.gst_satirlari = []
        self.dosyalar = None
        if kamera.startswith("dosya:"):
            klasor = kamera.split(":", 1)[1]
            self.dosyalar = sorted(glob.glob(str(Path(klasor) / "**" / "*.jp*g"), recursive=True))
            if not self.dosyalar:
                raise FileNotFoundError(f"{klasor} altinda jpg yok")
            self._i = 0
            return
        if gst:
            hat = f"{gst} ! videoconvert ! videoscale ! video/x-raw,format=RGB,width={genislik},height={yukseklik}"
        else:
            hat = boru_hatti(kamera, no, aygit, genislik, yukseklik)
        self.komut = ["gst-launch-1.0", "-q"] + shlex.split(hat) + ["!", "fdsink", "fd=1", "sync=false"]
        if os.path.isfile("/opt/t3-edgeai-env") and "EDGEAI_SDK_VERSION" not in os.environ:
            # TI eklentileri (tiovxisp, tiovxmultiscaler) Edge AI ortami yuklu degilse bulunamaz
            self.komut = ["bash", "-c", 'source /opt/t3-edgeai-env >/dev/null 2>&1; exec "$@"', "_"] + self.komut
        print("[kamera] " + " ".join(self.komut), file=sys.stderr)
        self.surec = subprocess.Popen(self.komut, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self.boyut = genislik * yukseklik * 3
        self.okuyucu = threading.Thread(target=self._oku, daemon=True)
        self.okuyucu.start()
        self.hata_okuyucu = threading.Thread(target=self._hata_oku, daemon=True)
        self.hata_okuyucu.start()

    def _oku(self):
        tampon = bytearray()
        while self.calisiyor:
            parca = self.surec.stdout.read(self.boyut - len(tampon))
            if not parca:
                self.hata = self.hata or "gst-launch sonlandi (kamera bulunamadi ya da boru hatti hatali)"
                break
            tampon.extend(parca)
            if len(tampon) == self.boyut:
                self.son = np.frombuffer(bytes(tampon), np.uint8).reshape(self.yukseklik, self.genislik, 3)
                self.sayac += 1
                tampon = bytearray()

    def _hata_oku(self):
        for satir in iter(self.surec.stderr.readline, b""):
            metin = satir.decode(errors="replace").rstrip()
            self.gst_satirlari.append(metin)
            print("[gst] " + metin, file=sys.stderr)

    def kare(self, zaman_asimi: float = 10.0) -> np.ndarray:
        if self.dosyalar is not None:
            from PIL import Image

            yol = self.dosyalar[self._i % len(self.dosyalar)]
            self._i += 1
            time.sleep(0.03)
            with Image.open(yol) as g:
                return np.asarray(g.convert("RGB").resize((self.genislik, self.yukseklik)))
        bitis = time.time() + zaman_asimi
        while self.son is None:
            if self.hata and not self.okuyucu.is_alive():
                time.sleep(0.3)  # gst hata satirlari gelsin
                ayrinti = " | ".join(self.gst_satirlari[-3:])
                if any("not-negotiated" in s or "not negotiated" in s for s in self.gst_satirlari):
                    ayrinti += (f"\nKamera {self.genislik}x{self.yukseklik} cozunurlugunu bu bicimde vermiyor olabilir. "
                                "Desteklenenleri gormek icin: v4l2-ctl -d <aygit> --list-formats-ext ; "
                                "sonra --cozunurluk 640x480 gibi bir deger ya da --kamera usb / usb-mjpeg deneyin.")
                raise RuntimeError(f"Kamera hatasi: {self.hata}. GStreamer: {ayrinti}\n"
                                   "Ipucu: sudo bash src/kart_kontrol.sh ile kamera aygitlarini kontrol edin; "
                                   "USB webcam icin --kamera usb --kamera-no <N> deneyin.")
            if time.time() > bitis:
                raise TimeoutError("Kameradan kare gelmedi. Boru hattini kamera_test.sh ile deneyin.")
            time.sleep(0.01)
        return self.son

    def kapat(self):
        self.calisiyor = False
        if self.dosyalar is None and self.surec.poll() is None:
            self.surec.terminate()
            try:
                self.surec.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.surec.kill()


def kamera_argumanlari(ayristirici: argparse.ArgumentParser):
    ayristirici.add_argument("--kamera", default="usb",
                             help="usb (USB kamera, varsayilan) | usb-mjpeg | imx708 (Camera Module 3) | "
                                  "imx219 (Camera v2) | dosya:<klasor>")
    ayristirici.add_argument("--kamera-no", type=int, default=0, help="CSI0=0, CSI1=1 ya da /dev/videoN numarasi")
    ayristirici.add_argument("--aygit", default=None, help="Aygit yolu (or. /dev/video2); verilirse no yok sayilir")
    ayristirici.add_argument("--gst", default=None, help="Kendi GStreamer kaynak boru hattiniz")
    ayristirici.add_argument("--cozunurluk", default=f"{GENISLIK}x{YUKSEKLIK}",
                             help="Kare boyutu GENxYUK (varsayilan 1280x720 = 720p; or. 640x480)")


def cozunurluk_coz(metin: str):
    try:
        g, y = (int(x) for x in metin.lower().split("x"))
        assert 160 <= g <= 4096 and 120 <= y <= 4096
        return g, y
    except Exception:
        raise SystemExit(f"--cozunurluk hatali: {metin} (ornek: 1280x720)")


def kameradan(args) -> Kamera:
    g, y = cozunurluk_coz(getattr(args, "cozunurluk", f"{GENISLIK}x{YUKSEKLIK}"))
    return Kamera(args.kamera, args.kamera_no, args.aygit, args.gst, genislik=g, yukseklik=y)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Kamerayi dene ve bir kare kaydet")
    kamera_argumanlari(a)
    a.add_argument("--kaydet", default="kamera_deneme.jpg")
    args = a.parse_args()
    k = kameradan(args)
    try:
        t0 = time.time()
        k.kare()
        ilk = time.time() - t0
        time.sleep(1.5)  # otomatik pozlama/beyaz dengesi otursun
        sayac0, t1 = k.sayac, time.time()
        time.sleep(2.0)
        fps = (k.sayac - sayac0) / (time.time() - t1) if k.dosyalar is None else 0
        from PIL import Image

        Image.fromarray(k.kare()).save(args.kaydet, quality=92)
        print(f"Tamam: {args.kaydet} kaydedildi ({k.genislik}x{k.yukseklik}). Ilk kare {ilk:.1f} sn'de geldi, ~{fps:.1f} FPS")
    finally:
        k.kapat()
