"""Doner olugun montaji ve kalibrasyonu icin servo yardimcisi.

  sudo python3 src/servo_kalibre.py --bekle          # servoyu 90 dereceye getirir (oluk takilirken)
  sudo python3 src/servo_kalibre.py --tara           # 0-36-72-108-144 derece bolmeleri sirayla gezer
  sudo python3 src/servo_kalibre.py --aci 75         # tek aci dener (ince ayar icin)

Servo karttaki pin 32'ye (GPIO-12) bagli olmali ve /boot/uEnv.txt'de
k3-am67a-t3-gem-o1-pwm-ecap0-gpio12.dtbo yuklu olmali. ESP32 kullaniyorsaniz --esp http://<ip> verin.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from canli import SERVO_ACILARI, KartServo  # noqa: E402


def main():
    a = argparse.ArgumentParser(description="Servo kalibrasyonu")
    a.add_argument("--servo", default="pwmchip0/0", help="Kart PWM kanali (varsayilan pwmchip0/0 = pin 32)")
    a.add_argument("--esp", default=None, help="ESP adresi, or. http://192.168.1.50 (kart PWM yerine)")
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--bekle", action="store_true", help="90 derece (bos/bekleme) konumu")
    g.add_argument("--tara", action="store_true", help="Bes bolmeyi sirayla gez")
    g.add_argument("--aci", type=float, help="Tek aci (0-180)")
    a.add_argument("--sure", type=float, default=2.0, help="Taramada her konumda bekleme (sn)")
    args = a.parse_args()

    if args.esp:
        if args.aci is not None:
            a.error("--aci yalniz kart PWM'i ile calisir; ESP bolme adlariyla calisir (--tara / --bekle)")
        ad_bul = {v: k for k, v in SERVO_ACILARI.items()}

        def git(derece):
            urllib.request.urlopen(f"{args.esp.rstrip('/')}/ac?bolme={ad_bul[derece]}", timeout=3).read()
    else:
        servo = KartServo(args.servo)
        git = servo.aci

    if args.bekle:
        git(SERVO_ACILARI["bos"])
        print("Servo 90 derecede. Olugu, agzi gobekteki 108 derece isaretine (METAL-KAGIT arasi) bakacak sekilde takin.")
    elif args.aci is not None:
        git(args.aci)
        print(f"Servo {args.aci:.0f} derecede.")
    else:
        for ad in ("plastik", "cam", "metal", "kagit", "organik", "bos"):
            git(SERVO_ACILARI[ad])
            print(f"{ad:8s} -> {SERVO_ACILARI[ad]:3d} derece")
            time.sleep(args.sure)


if __name__ == "__main__":
    main()
