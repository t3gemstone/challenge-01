"""DINOv2 sıfır-atış (eğitimsiz) deneyi: test bölgelerinde (10, 11) ön bilgili ve ön bilgisiz arama isabeti.

Bizim ResNet18 ile aynı veri, aynı galeri ve aynı ön bilgi protokolü (training/onbilgi_deneyi.py).
Tanımlayıcılar: CLS belirteci ve yama belirteçlerinin GeM ortalaması (AnyLoc benzeri basit sürüm).
Kullanım: python training/dinov2_deneyi.py [vits14|vitb14 ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

YEREL = Path.home() / "visloc_yerel"
CACHE = YEREL / "cache_v2"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
BOYUT = 224
YARICAPLAR = [100, 200, 300, 500, 1000, None]


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def yukle(yollar):
    return torch.from_numpy(np.stack([np.asarray(Image.open(CACHE / p).convert("RGB").resize((BOYUT, BOYUT), Image.BILINEAR))
                                      for p in yollar])).permute(0, 3, 1, 2).float().div(255)


@torch.no_grad()
def tanimla(model, yollar, tta=False, bs=64):
    cls_l, gem_l = [], []
    for i in range(0, len(yollar), bs):
        x = ((yukle(yollar[i:i + bs]).to(DEV)) - MEAN) / STD
        rots = range(4) if tta else range(1)
        c_r, g_r = [], []
        for k in rots:
            o = model.forward_features(torch.rot90(x, k, (2, 3)))
            c = F.normalize(o["x_norm_clstoken"], dim=-1)
            pt = o["x_norm_patchtokens"].clamp(min=1e-6)
            g = F.normalize(pt.pow(3).mean(1).pow(1 / 3), dim=-1)
            c_r.append(c)
            g_r.append(g)
        cls_l.append(torch.stack(c_r, 1).cpu())
        gem_l.append(torch.stack(g_r, 1).cpu())
    return torch.cat(cls_l).numpy(), torch.cat(gem_l).numpy()   # (N, k, D)


def degerlendir(Q, G, q_lat, q_lon, g_lat, g_lon, ad):
    rng = np.random.default_rng(0)
    S = np.einsum("qkd,gd->qgk", Q, G[:, 0]).max(-1)   # (Nq, Ng) en iyi yön
    print(f"  [{ad}]  ön bilgi | %<50 m | %<100 m | medyan")
    for R in YARICAPLAR:
        h = []
        for i in range(len(q_lat)):
            if R is None:
                idx = np.arange(len(g_lat))
            else:
                a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, R / 2)
                pla = q_lat[i] + r * np.cos(a) / 111320.0
                plo = q_lon[i] + r * np.sin(a) / (111320.0 * np.cos(np.radians(q_lat[i])))
                idx = np.nonzero(hav(pla, plo, g_lat, g_lon) <= R)[0]
            j = idx[np.argmax(S[i, idx])]
            h.append(hav(q_lat[i], q_lon[i], g_lat[j], g_lon[j]))
        h = np.array(h)
        et = "yok" if R is None else f"±{R} m"
        print(f"  {'':>{len(ad) + 2}} {et:>8} | {np.mean(h <= 50) * 100:6.1f} | {np.mean(h <= 100) * 100:7.1f} | {np.median(h):5.0f} m")


def main():
    modeller = sys.argv[1:] or ["vits14"]
    pairs = pd.read_csv(CACHE / "pairs_index.csv", dtype={"region": str})
    gal = pd.read_csv(CACHE / "gallery_index.csv", dtype={"region": str})
    for mad in modeller:
        t0 = time.time()
        model = torch.hub.load("facebookresearch/dinov2", f"dinov2_{mad}").to(DEV).eval()
        print(f"\n##### DINOv2 {mad} ({sum(p.numel() for p in model.parameters()) / 1e6:.0f} M parametre)", flush=True)
        for reg in ["10", "11"]:
            q = pairs[(pairs.split == "test") & (pairs.region == reg)].sort_values("filename")
            g = gal[gal.region == reg]
            qc, qg = tanimla(model, q.drone_path.tolist(), tta=True)
            gc, gg = tanimla(model, g.sat_path.tolist())
            print(f"=== Bölge {reg}: {len(q)} sorgu, {len(g)} karo ({time.time() - t0:.0f} sn)", flush=True)
            for ad, Q, G in (("CLS", qc, gc), ("GeM", qg, gg)):
                degerlendir(Q, G, q.lat.values, q.lon.values, g.lat.values, g.lon.values, ad)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
