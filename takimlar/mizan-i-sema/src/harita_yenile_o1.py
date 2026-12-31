#!/usr/bin/env python3
"""SHS-VisNav — T3-GEM-O1 TIDL INT8 NPU uzerinde cok olcekli (45m / 75m / 115m) hizli harita indeksleyici.

Kullanim (kartta):
  source /opt/t3-edgeai-env
  sudo python3 /home/gemstone/shs_ucus/harita_yenile_o1.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visloc_xfeat import XFeatCikarici, xfeat_oturum_olustur  # noqa: E402


def main():
    saha = Path("/home/gemstone/saha_test")
    meta = json.loads((saha / "meta.json").read_text(encoding="utf-8"))
    mosaic = cv2.imread(str(saha / "mosaic.jpg"))
    if mosaic is None:
        raise FileNotFoundError(f"mosaic.jpg bulunamadi: {saha / 'mosaic.jpg'}")

    sess, prov = xfeat_oturum_olustur("/home/gemstone/tidl_test", "otomatik")
    cik = XFeatCikarici(sess, top_k=320, nms_k=3, skor_esigi=0.04)
    print(f"[INDEKS] Saglayici={prov} | Harita={meta['w']}x{meta['h']} ({meta['w']*meta['mpp']:.0f}m)", flush=True)

    # 3 olcek: 45m (alcak irtifa / dar FOV), 75m (orta irtifa), 115m (yuksek irtifa)
    olcekler = (45.0, 75.0, 115.0)
    t0 = time.time()
    lats, lons, scales, counts, pts_list, des_list = [], [], [], [], [], []
    for patch_m in olcekler:
        patch_px = int(round(patch_m / meta["mpp"]))
        stride_px = int(round(patch_px * 0.60))
        n_bas = len(lats)
        for y in range(0, meta["h"] - patch_px + 1, stride_px):
            for x in range(0, meta["w"] - patch_px + 1, stride_px):
                crop = cv2.resize(mosaic[y:y + patch_px, x:x + patch_px], (256, 256), interpolation=cv2.INTER_AREA)
                pts, des, _ = cik.cikar(crop)
                if len(pts) < 20:
                    continue
                cx, cy = x + patch_px / 2.0, y + patch_px / 2.0
                lon = meta["lon_w"] + (cx / meta["w"]) * (meta["lon_e"] - meta["lon_w"])
                lat = meta["lat_n"] - (cy / meta["h"]) * (meta["lat_n"] - meta["lat_s"])
                lats.append(lat)
                lons.append(lon)
                scales.append(patch_m)
                counts.append(len(pts))
                pts_list.append(pts)
                des_list.append(des)
        print(f"  Olcek {patch_m:5.1f} m ({patch_px:3d} px) -> {len(lats) - n_bas} karo", flush=True)

    pts_flat = np.concatenate(pts_list, axis=0).astype(np.float16)
    des_flat = np.clip(np.rint(np.concatenate(des_list, axis=0) * 127.0), -127, 127).astype(np.int8)
    out_p = saha / "db_xfeat_k320_fast.npz"
    np.savez(
        out_p,
        lat=np.array(lats, dtype=np.float64),
        lon=np.array(lons, dtype=np.float64),
        scale_m=np.array(scales, dtype=np.float32),
        counts=np.array(counts, dtype=np.int32),
        pts=pts_flat,
        des=des_flat,
    )
    print(
        f"[INDEKS] TAMAM: {len(lats)} karo {time.time() - t0:.1f} sn'de NPU'da indekslendi -> "
        f"{out_p} ({out_p.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
