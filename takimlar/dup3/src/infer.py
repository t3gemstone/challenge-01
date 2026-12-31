"""Tek dosya ya da canlı mikrofon ile anomali tespiti.

  python3 src/infer.py --wav kayit.wav
  python3 src/infer.py --canli [--cihaz plughw:1,0]     # arecord ile mikrofondan, 10 sn kayan pencere, 2 sn'de bir skor
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skorlayici import yukle         # noqa: E402
from akis import Akis                # noqa: E402
from ozellik import SR, ses_yukle    # noqa: E402

KOK = Path(__file__).resolve().parent.parent


def goster(skor, esik, sure_ms, durum=None):
    if durum is None:
        durum = "ANOMALI" if skor > esik else "normal "
    print(f"[{durum}] skor={skor:.3f} esik={esik:.3f} ({sure_ms:.1f} ms)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(KOK / "model"))
    ap.add_argument("--wav")
    ap.add_argument("--canli", action="store_true")
    ap.add_argument("--cihaz", default="default")
    ap.add_argument("--pencere", type=float, default=10.0, help="canlı modda kayan pencere (sn); eğitim klipleriyle aynı olsun")
    ap.add_argument("--adim", type=float, default=2.0, help="kaç saniyede bir skor")
    ap.add_argument("--marj", type=float, default=1.3, help="eşik güvenlik çarpanı (yanlış alarm çoksa artır)")
    ap.add_argument("--ardisik", type=int, default=1,
                    help="alarm için art arda kaç pencerenin eşiği aşması gerekir (varsayılan 1 = kapalı). "
                         "Pencereler üst üste bindiği için anlık gürültüyü bastırmak ~pencere/adım+2 ister; alarm o kadar gecikir")
    ap.add_argument("--saglayici", default="CPUExecutionProvider")
    a = ap.parse_args()
    sk = yukle(a.model, a.saglayici)
    esik = sk.esik * a.marj       # güvenlik payı: az kalibrasyon verisinde yanlış alarmı azaltır
    if a.wav:
        t0 = time.perf_counter()
        s = sk.skor(ses_yukle(a.wav))
        goster(s, esik, (time.perf_counter() - t0) * 1000)
    elif a.canli:
        adim = int(SR * a.adim)
        tam = int(SR * a.pencere)
        komut = ["arecord", "-D", a.cihaz, "-f", "S16_LE", "-r", str(SR), "-c", "1", "-t", "raw", "-q"]
        p = subprocess.Popen(komut, stdout=subprocess.PIPE)
        tampon = np.zeros(0, np.float32)
        gelen = 0                      # mikrofondan alınan toplam örnek (mutlak konum)
        seri = 0                       # eşiği art arda aşan pencere sayısı
        akis = Akis(sk) if hasattr(sk, "emb") else None
        try:
            while True:
                ham = p.stdout.read(adim * 2)
                if len(ham) < adim * 2:
                    break
                tampon = np.concatenate([tampon, np.frombuffer(ham, np.int16).astype(np.float32) / 32768.0])[-tam:]
                gelen += adim
                if len(tampon) < tam:         # pencere dolana kadar skor verme (ısınma)
                    continue
                t0 = time.perf_counter()
                # YAMNet çerçeveleri önbellekte tutulur, yalnızca yeni ses işlenir (kademeli karar dahil)
                s = akis.skor(tampon, gelen - len(tampon)) if akis else sk.skor(tampon)
                seri = seri + 1 if s > esik else 0
                if a.ardisik <= 1:
                    durum = None
                else:
                    durum = "ANOMALI" if seri >= a.ardisik else ("suphe  " if seri else "normal ")
                goster(s, esik, (time.perf_counter() - t0) * 1000, durum)
        except KeyboardInterrupt:
            pass
        finally:
            p.terminate()
            if akis and akis.b.toplam:
                print(f"özet: {akis.b.toplam} pencere, YAMNet {akis.b.yamnet_cagri} kez çağrıldı, "
                      f"{akis.hesaplanan} çerçeve hesaplandı", file=sys.stderr)
    else:
        ap.error("--wav ya da --canli verin")


if __name__ == "__main__":
    main()
