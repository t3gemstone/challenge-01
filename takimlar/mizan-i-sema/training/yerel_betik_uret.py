"""v2 notebook'unun 8-11. hücrelerinden yerel (Windows, RTX 4050) eğitim betiği üretir."""
import json
import sys
from pathlib import Path

nb_yolu, cikti = Path(sys.argv[1]), Path(sys.argv[2])
nb = json.loads(nb_yolu.read_text(encoding="utf-8"))
kodlar = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def bul(isaret):
    eslesen = [k for k in kodlar if isaret in k]
    assert len(eslesen) == 1, isaret
    return eslesen[0]


hucreler = [bul("class CircleMask"), bul("EPOCHS = "), bul("best_state = torch.load(BEST_CKPT"), bul("import onnxruntime as ort")]

BASLIK = r'''"""VisLoc v2 — YEREL eğitim (Colab'sız). gemstone_visloc_colab_v2.ipynb 8-11. hücrelerinden otomatik üretildi.

Hazırlık (Drive'dan indir):
    C:/Users/<kullanici>/visloc_yerel/cache_v2.zip                  (Drive: T3_Gemstone_VisLoc/cache_v2.zip)
    C:/Users/<kullanici>/visloc_yerel/checkpoints_v2/last_ckpt.pt   (varsa; eğitim kaldığı epoch'tan sürer)
    C:/Users/<kullanici>/visloc_yerel/logs_v2/history.csv           (varsa; geçmiş epoch satırları korunur)
    (Klasör VISLOC_YEREL ortam değişkeniyle değiştirilebilir.)
Çalıştırma:
    python gemstone/egitim/yerel_egit.py
Eğitim bitmiş/erken durmuşsa yeniden çalıştırmak yalnız test (10) ve dışa aktarmayı (11) yapar.
Not: test-seti paketi (12. hücre) ham veri seti istediği için Colab'da üretilir.
"""
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from tqdm.auto import tqdm

# OneDrive DIŞINDA tutulur (on binlerce küçük dosya OneDrive senkronunu boğmasın)
KOK = Path(os.environ.get("VISLOC_YEREL", str(Path.home() / "visloc_yerel")))
LOCAL_CACHE = KOK / "cache_v2"
CKPT_DIR, LOG_DIR, EXPORT_DIR = KOK / "checkpoints_v2", KOK / "logs_v2", KOK / "export_v2"
for d in (KOK, CKPT_DIR, LOG_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Cihaz:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)

IMG_SIZE = 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
GRID_STEP_M = 60.0
CORRIDOR_M = 400.0


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(np.asarray(lat2) - np.asarray(lat1))
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


if not (LOCAL_CACHE / "region_scales.json").exists():
    z = KOK / "cache_v2.zip"
    assert z.exists(), f"Önbellek yok: {z} (Drive'dan T3_Gemstone_VisLoc/cache_v2.zip indirip buraya koyun)"
    print("cache_v2.zip açılıyor...", flush=True)
    t0 = time.time()
    zipfile.ZipFile(z).extractall(KOK)
    print(f"Açıldı ({time.time() - t0:.0f} sn)", flush=True)

pairs_df = pd.read_csv(LOCAL_CACHE / "pairs_index.csv", dtype={"region": str})
gallery_df = pd.read_csv(LOCAL_CACHE / "gallery_index.csv", dtype={"region": str})
REGION_SCALE = json.loads((LOCAL_CACHE / "region_scales.json").read_text())
GALLERY_SCALES = REGION_SCALE["_gallery_scales"]
EVAL_PAIR_SCALE = GALLERY_SCALES[len(GALLERY_SCALES) // 2]
print(f"Çiftler: {len(pairs_df)} | galeri: {len(gallery_df)} | galeri ölçekleri {GALLERY_SCALES}", flush=True)
'''

govde = "\n\n# " + "=" * 100 + "\n" + "\n\n".join(hucreler)
# Windows: DataLoader worker'ları betiği yeniden içe aktarır -> worker yok (veri küçük, hız kaybı az)
govde = govde.replace("num_workers=2", "num_workers=0")
# Arka planda log dosyasına \r ilerleme çubuğu dökmesin
govde = govde.replace("leave=False)", "leave=False, disable=not sys.stderr.isatty())")
govde = govde.replace("print(f\"Epoch {epoch:02d}", "print(f\"[{time.strftime('%H:%M')}] Epoch {epoch:02d}")

kod = BASLIK + govde.replace("num_workers=2", "num_workers=0") + "\nprint('[BİTTİ] yerel_egit.py', flush=True)\n"
compile(kod, str(cikti), "exec")
cikti.write_text(kod, encoding="utf-8")
print("OK:", cikti)
