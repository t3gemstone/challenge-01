"""Mikrofondan etiketli eğitim kaydı alır (16 kHz mono WAV).

Kayıtlar VERI_DIZINI/kayitlar/<sinif>/<sinif>_<oturum>_<tarih-saat>.wav olarak saklanır ve repoya girmez.
Kayıt sırasında kimse konuşmamalıdır (kişisel veri / KVKK).

Örnekler:
  python training/kaydet.py --liste                         # mikrofonları göster
  python training/kaydet.py fan --sure 120 --oturum hiz1    # 2 dakika fan sesi
  python training/kaydet.py fon --sure 60 --cihaz 0
Sınıf adı serbesttir (fan, fon, klima, supurge, sessiz, drone ...); küçük harf ve alt çizgi kullanın.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

REPO_KOKU = Path(__file__).resolve().parents[3]
VERI = Path(os.environ.get("VERI_DIZINI", REPO_KOKU.parent / "data"))
SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sinif", nargs="?")
    ap.add_argument("--sure", type=float, default=60, help="saniye")
    ap.add_argument("--oturum", default="1", help="ör. hiz1, yakin, uzak")
    ap.add_argument("--cihaz", default=None, help="mikrofon numarası ya da adı (--liste)")
    ap.add_argument("--liste", action="store_true")
    a = ap.parse_args()

    import sounddevice as sd
    if a.liste or not a.sinif:
        print(sd.query_devices())
        return
    if not re.fullmatch(r"[a-z0-9_]+", a.sinif + a.oturum):
        sys.exit("sınıf/oturum adında yalnızca küçük harf, rakam ve alt çizgi kullanın")
    cihaz = int(a.cihaz) if a.cihaz and a.cihaz.isdigit() else a.cihaz
    hedef = VERI / "kayitlar" / a.sinif
    hedef.mkdir(parents=True, exist_ok=True)
    yol = hedef / f"{a.sinif}_{a.oturum}_{time.strftime('%Y%m%d_%H%M%S')}.wav"

    print(f"Kayıt: {a.sinif} / {a.oturum}, {a.sure:.0f} s -> {yol}")
    for i in (3, 2, 1):
        print(f"  {i}...", flush=True)
        time.sleep(1)
    print("  KAYIT BAŞLADI (Ctrl+C ile erken bitir)")
    parcalar = []
    t0 = time.time()
    try:
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=cihaz) as akis:
            while time.time() - t0 < a.sure:
                blok, _ = akis.read(SR // 2)
                parcalar.append(blok[:, 0].copy())
                tepe = float(np.abs(blok).max())
                cubuk = "#" * int(40 * min(1.0, tepe))
                print(f"\r  {time.time() - t0:5.1f} s  seviye |{cubuk:<40}|", end="", flush=True)
    except KeyboardInterrupt:
        pass
    x = np.concatenate(parcalar) if parcalar else np.zeros(0, np.float32)
    with wave.open(str(yol), "wb") as w:  # 16 kHz mono 16 bit PCM (soundfile gerekmez)
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.clip(np.round(x * 32767), -32768, 32767).astype("<i2").tobytes())
    tepe = float(np.abs(x).max()) if len(x) else 0.0
    print(f"\n  Kaydedildi: {len(x) / SR:.1f} s, tepe genlik {tepe:.3f}")
    if tepe < 0.01:
        print("  UYARI: ses çok düşük, mikrofonu/cihaz seçimini kontrol edin")
    if tepe > 0.99:
        print("  UYARI: kırpılma var, mikrofon kazancını düşürün ya da uzaklaşın")


if __name__ == "__main__":
    main()
