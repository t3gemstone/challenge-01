"""Sifir Atik Asistani - canli uygulama (demo videosu bununla cekilir).

  sudo su
  source /opt/t3-edgeai-env
  python3 src/canli.py --kamera imx708                       # yalniz ekran (tarayici)
  python3 src/canli.py --kamera imx708 --esp http://192.168.1.50   # ESP32/ESP8266 servoyu surer
  python3 src/canli.py --kamera imx708 --servo pwmchip0/0          # servo dogrudan kart PWM pininde
  python3 src/canli.py --kamera imx708 --ir-hat GPIO17             # IR sensor nesne gorunce calis

Onizleme: http://<kart-ip>:8080
Karar mantigi: son N karenin en az M'sinde ayni sinif ve ortalama guven >= esik ise karar verilir.
'bos' (tepsi bos) karari gelince sistem bir sonraki atiga hazirlanir.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter, deque
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cekirdek import (VARSAYILAN_OMURGA, VARSAYILAN_SINIFLANDIRICI, Omurga,  # noqa: E402
                      Siniflandirici, kirpma_kutusu, ozellik_donustur)
from kamera import kamera_argumanlari, kameradan  # noqa: E402
from onizleme import Onizleme, etiketle  # noqa: E402

# Servo acilari (tek servo bir oluk/gostergeyi dogru bolmeye cevirir). ESP kodundaki tabloyla ayni.
SERVO_ACILARI = {"plastik": 0, "cam": 36, "metal": 72, "kagit": 108, "organik": 144, "bos": 90}
RENKLER = {"plastik": (255, 210, 0), "cam": (0, 200, 255), "metal": (200, 200, 200),
           "kagit": (60, 140, 255), "organik": (0, 200, 80), "bos": (150, 150, 150)}


class EspIstemcisi:
    """ESP32/ESP8266'ya yerel agdan komut gonderir (bloklamaz)."""

    def __init__(self, adres: str):
        self.adres = adres.rstrip("/")

    def gonder(self, bolme: str):
        def is_():
            url = f"{self.adres}/ac?bolme={urllib.parse.quote(bolme)}"
            try:
                urllib.request.urlopen(url, timeout=1.5).read()
                print(f"[esp] {url} -> tamam")
            except Exception as hata:
                print(f"[esp] {url} -> HATA: {hata}")
        threading.Thread(target=is_, daemon=True).start()


class KartServo:
    """Kartin PWM pini ile servo (50 Hz). Ornek: --servo pwmchip0/0 (GPIO-12, overlay: pwm-ecap0-gpio12)."""

    def __init__(self, tanim: str):
        cip, kanal = tanim.split("/")
        self.cip = Path("/sys/class/pwm") / cip
        self.pwm = self.cip / f"pwm{kanal}"
        if not self.pwm.exists():
            (self.cip / "export").write_text(kanal)
            time.sleep(0.2)
        (self.pwm / "period").write_text("20000000")
        (self.pwm / "duty_cycle").write_text("1500000")
        (self.pwm / "enable").write_text("1")

    def aci(self, derece: float):
        derece = max(0.0, min(180.0, derece))
        sure_ns = int(500000 + derece / 180.0 * 2000000)  # 0.5 ms .. 2.5 ms
        (self.pwm / "duty_cycle").write_text(str(sure_ns))


class IrSensor:
    """Kizilotesi engel sensoru (gpiod araclari ile). Cogu modul nesne varken 0 (LOW) verir."""

    def __init__(self, hat_adi: str, aktif_dusuk: bool = True):
        bul = subprocess.run(["gpiofind", hat_adi], capture_output=True, text=True)
        if bul.returncode != 0 or not bul.stdout.strip():
            raise RuntimeError(f"GPIO hatti bulunamadi: {hat_adi} (gpioinfo ile adlara bakin)")
        self.cip, self.hat = bul.stdout.split()
        self.aktif_dusuk = aktif_dusuk

    def nesne_var(self) -> bool:
        cikti = subprocess.run(["gpioget", self.cip, self.hat], capture_output=True, text=True).stdout.strip()
        deger = cikti == "1"
        return (not deger) if self.aktif_dusuk else deger


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kamera_argumanlari(a)
    a.add_argument("--omurga", default=str(VARSAYILAN_OMURGA))
    a.add_argument("--siniflandirici", default=str(VARSAYILAN_SINIFLANDIRICI))
    a.add_argument("--esik", type=float, default=0.60, help="Karar icin en dusuk ortalama guven")
    a.add_argument("--pencere", type=int, default=6, help="Oylamaya katilan son kare sayisi")
    a.add_argument("--cogunluk", type=int, default=4, help="Karar icin gereken ayni oy sayisi")
    a.add_argument("--esp", default=None, help="ESP adresi, or. http://192.168.1.50")
    a.add_argument("--servo", default=None, help="Kart PWM servo, or. pwmchip0/0")
    a.add_argument("--ir-hat", default=None, help="IR sensor GPIO hat adi, or. GPIO17")
    a.add_argument("--ir-aktif-yuksek", action="store_true", help="Sensor nesne varken 1 veriyorsa")
    a.add_argument("--port", type=int, default=8080)
    a.add_argument("--saglayici", choices=["tidl", "cpu"], default="tidl")
    args = a.parse_args()

    sf = Siniflandirici(args.siniflandirici)
    omurga = Omurga(args.omurga, args.saglayici)
    mod = sf.on_isleme if sf.on_isleme in ("ham", "normalize") else omurga.on_isleme
    esp = EspIstemcisi(args.esp) if args.esp else None
    servo = KartServo(args.servo) if args.servo else None
    ir = IrSensor(args.ir_hat, not args.ir_aktif_yuksek) if args.ir_hat else None
    kamera = kameradan(args)
    onizleme = Onizleme(args.port)
    bos_sinif = "bos"

    oylar = deque(maxlen=args.pencere)
    son_eylem = None
    sayac = Counter()
    fps_zaman = deque(maxlen=30)
    print("Calisiyor. Durdurmak icin Ctrl+C")
    try:
        while True:
            kare = kamera.kare()
            g = Image.fromarray(kare)
            t0 = time.perf_counter()
            nesne = ir.nesne_var() if ir else True
            if nesne:
                ozellik = ozellik_donustur(omurga.ham_cikti(omurga.tensore_cevir(g, mod)))
                sinif, guven, p = sf.tahmin(ozellik)
            else:
                sinif, guven = bos_sinif, 1.0
            gecikme = (time.perf_counter() - t0) * 1000
            fps_zaman.append(time.perf_counter())
            oylar.append((sinif, guven))

            # karar
            karar = None
            sayim = Counter(s for s, _ in oylar)
            aday, adet = sayim.most_common(1)[0]
            ort_guven = sum(gv for s, gv in oylar if s == aday) / adet
            if len(oylar) == oylar.maxlen and adet >= args.cogunluk and ort_guven >= args.esik:
                karar = aday
            if karar == bos_sinif:
                son_eylem = None  # tepsi bosaldi: yeni atiga hazir
            elif karar and karar != son_eylem:
                son_eylem = karar
                sayac[karar] += 1
                print(f"[KARAR] {karar}  (guven {ort_guven:.2f})")
                if esp:
                    esp.gonder(karar)
                if servo:
                    servo.aci(SERVO_ACILARI.get(karar, 90))

            fps = (len(fps_zaman) - 1) / (fps_zaman[-1] - fps_zaman[0]) if len(fps_zaman) > 1 else 0.0
            durum = "KARAR: " + karar.upper() if karar else ("EMIN DEGILIM" if ort_guven < args.esik else "...")
            renk = RENKLER.get(karar or "", (255, 80, 80))
            satirlar = [
                f"{sinif} %{guven * 100:.0f}   {durum}",
                f"{'TIDL hizlandirici' if omurga.tidl_aktif else 'CPU'} | {gecikme:.1f} ms | {fps:.1f} FPS",
                "Sayac: " + ", ".join(f"{k}:{v}" for k, v in sayac.items()),
            ]
            onizleme.guncelle(etiketle(g, satirlar, kirpma_kutusu(g.width, g.height), renk),
                              {"metin": satirlar[0], "sinif": sinif, "guven": guven, "karar": karar})
    except KeyboardInterrupt:
        print("\nDurduruldu. Sayac:", dict(sayac))
    finally:
        kamera.kapat()
        if servo:
            servo.aci(90)


if __name__ == "__main__":
    main()
