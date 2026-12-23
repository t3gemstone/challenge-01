#!/usr/bin/env python3
"""
Drone kamerasindan yakalanan karelerden super cozunurluk test seti uretir.
  python3 training/sr_test_seti_hazirla.py <kare_klasoru>   (kare_*.png, 1280x960, kademe 0 yayini)

Her kare icin test-seti/sr/<ad>.npz:
  yuksek: 960x720 referans (kademe 0 karesinden kucultulmus)
  dusuk : 480x360 girdi = referansin bicubic ile yarisi + JPEG (kalite 50) sikistirma bozulmasi
          (kademe 2'nin dusuk bit hizli goruntusunu taklit eder)
QuickSR egitim verisi (DIV2K) ile bu kareler arasinda ortak goruntu yoktur.
"""
import glob, io, os, sys
import numpy as np
from PIL import Image

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cikti = os.path.join(KOK, "test-seti", "sr"); os.makedirs(cikti, exist_ok=True)
for f in glob.glob(os.path.join(cikti, "*.npz")):
    os.remove(f)
for yol in sorted(glob.glob(os.path.join(sys.argv[1], "*.png"))):
    hr = Image.open(yol).convert("RGB").resize((960, 720), Image.BICUBIC)
    lr = hr.resize((480, 360), Image.BICUBIC)
    b = io.BytesIO(); lr.save(b, "JPEG", quality=50); lr = Image.open(b).convert("RGB")
    ad = os.path.splitext(os.path.basename(yol))[0].lower()
    np.savez_compressed(os.path.join(cikti, "sr_" + ad + ".npz"), dusuk=np.asarray(lr), yuksek=np.asarray(hr))
    print(ad)
