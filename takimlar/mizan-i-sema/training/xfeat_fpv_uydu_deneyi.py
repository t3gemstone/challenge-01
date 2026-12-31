"""
Deney: 3 Eylul FPV Videosu (ileri bakan kamera) <-> Uydu Haritasi (tepeden)
Gercek GPS (raw_20260903_113543_gps.csv) ile metre cinsinden dogrudan olcum.
Yalnizca yerel PC deneyi (uydu karolari yerel gecici klasorde tutulur, repoya konmaz).
"""
import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

LOGS = Path(r"C:\Users\enim_\OneDrive\Desktop\new_sim3\Drones of War Teknofest\src\logs")
SYNC = Path(r"c:\Users\enim_\OneDrive\Desktop\SHSv2\01_Goruntu_Gudum\gemstone\veri\fpv_senkron")
SAT_CACHE = Path(r"C:\Users\enim_\visloc_yerel\siirt_uydu_z17")
SAT_CACHE.mkdir(parents=True, exist_ok=True)

VID_Q = LOGS / "raw_20260903_113543.mp4"
CSV_Q = SYNC / "raw_20260903_113543_gps.csv"


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def deg2num(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def num2deg(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


def fetch_satellite_mosaic(lat_min, lat_max, lon_min, lon_max, zoom=17):
    pad = 0.0025  # ~250 m tampon
    x0, y0 = deg2num(lat_max + pad, lon_min - pad, zoom)
    x1, y1 = deg2num(lat_min - pad, lon_max + pad, zoom)
    xs = range(min(x0, x1), max(x0, x1) + 1)
    ys = range(min(y0, y1), max(y0, y1) + 1)

    mosaic = np.zeros((len(ys) * 256, len(xs) * 256, 3), dtype=np.uint8)
    print(f"[UYDU] Zoom {zoom}: {len(xs)}x{len(ys)} = {len(xs)*len(ys)} karo indiriliyor...", flush=True)
    for iy, ty in enumerate(ys):
        for ix, tx in enumerate(xs):
            p = SAT_CACHE / f"z{zoom}_{tx}_{ty}.jpg"
            if not p.exists():
                url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    p.write_bytes(r.read())
            im = cv2.imread(str(p))
            if im is not None:
                mosaic[iy * 256:(iy + 1) * 256, ix * 256:(ix + 1) * 256] = im

    lt_lat, lt_lon = num2deg(min(xs), min(ys), zoom)
    rb_lat, rb_lon = num2deg(max(xs) + 1, max(ys) + 1, zoom)
    print(f"[UYDU] Mozaik hazir: {mosaic.shape[1]}x{mosaic.shape[0]} px | bounds=({lt_lat:.5f},{lt_lon:.5f})..({rb_lat:.5f},{rb_lon:.5f})", flush=True)
    return mosaic, (lt_lat, lt_lon, rb_lat, rb_lon)


def main():
    df = pd.read_csv(CSV_Q)
    air = df[df["alt_m"] >= 60.0].reset_index(drop=True)
    mosaic, bounds = fetch_satellite_mosaic(
        float(air["lat"].min()), float(air["lat"].max()),
        float(air["lon"].min()), float(air["lon"].max()), zoom=17
    )
    lt_lat, lt_lon, rb_lat, rb_lon = bounds
    H_m, W_m = mosaic.shape[:2]

    # Uydu mozaigini 320x320 karolara (128 px adimla) bol
    tile_px = 320
    step_px = 128
    gal_crops, gal_lats, gal_lons = [], [], []
    for y in range(0, H_m - tile_px + 1, step_px):
        for x in range(0, W_m - tile_px + 1, step_px):
            cx, cy = x + tile_px * 0.5, y + tile_px * 0.5
            glat = lt_lat + (cy / H_m) * (rb_lat - lt_lat)
            glon = lt_lon + (cx / W_m) * (rb_lon - lt_lon)
            gal_crops.append(cv2.resize(mosaic[y:y + tile_px, x:x + tile_px], (256, 256)))
            gal_lats.append(glat)
            gal_lons.append(glon)
    gal_lats = np.array(gal_lats)
    gal_lons = np.array(gal_lons)
    print(f"[GALERI] {len(gal_crops)} uydu karosu olusturuldu.", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=512, trust_repo=True)
    xfeat.dev = torch.device(dev)
    xfeat.net = xfeat.net.to(dev).eval()

    # Galeri ozellikleri
    g_feats = []
    for im in gal_crops:
        with torch.no_grad():
            out = xfeat.detectAndCompute(im, top_k=512)[0]
        g_feats.append((out["keypoints"].cpu().numpy(), out["descriptors"].cpu().numpy()))

    # 3 Eylul'den 30 yuksek irtifa (alt >= 60 m) karesi sec
    sel = np.linspace(0, len(air) - 1, min(30, len(air)), dtype=int)
    sub = air.iloc[sel].reset_index(drop=True)
    cap = cv2.VideoCapture(str(VID_Q))

    q_data = []
    for _, row in sub.iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["video_frame_idx"]))
        ok, frame = cap.read()
        if not ok or frame is None or frame.mean() < 20.0:
            continue
        # Gokyuzu + OSD + pervane kenarlarini atip sadece alt-orta yer bolgesini al
        h, w = frame.shape[:2]
        ground = frame[int(h * 0.45):int(h * 0.95), int(w * 0.12):int(w * 0.88)]
        ground_256 = cv2.resize(ground, (256, 256), interpolation=cv2.INTER_AREA)

        # Pusula (yaw_deg) bilgisiyle kuzeye yaklasik hizalama + 4 yon kontrolu
        rots = []
        for k in range(4):
            r_im = np.rot90(ground_256, k).copy()
            with torch.no_grad():
                out = xfeat.detectAndCompute(r_im, top_k=512)[0]
            rots.append((out["keypoints"].cpu().numpy(), out["descriptors"].cpu().numpy()))
        q_data.append((rots, float(row["lat"]), float(row["lon"]), float(row["alt_m"]), int(row["video_frame_idx"])))
    cap.release()

    del xfeat
    if dev == "cuda":
        torch.cuda.empty_cache()

    errors, inliers = [], []
    for i, (rots, qlat, qlon, alt_m, fidx) in enumerate(q_data):
        best_inl, best_gi = -1, 0
        for gi, (gk, gd) in enumerate(g_feats):
            if len(gd) < 8:
                continue
            for qk, qd in rots:
                if len(qd) < 8:
                    continue
                sim = qd @ gd.T
                i2j = np.argmax(sim, axis=1)
                j2i = np.argmax(sim, axis=0)
                idx_q = np.arange(len(qd))
                mutual = (j2i[i2j] == idx_q) & (sim[idx_q, i2j] > 0.78)
                n_m = int(mutual.sum())
                if n_m <= best_inl:
                    continue
                if n_m >= 8:
                    _, mask = cv2.findHomography(qk[mutual], gk[i2j[mutual]], cv2.RANSAC, 5.0)
                    inl = int(mask.sum()) if mask is not None else 0
                else:
                    inl = n_m
                if inl > best_inl:
                    best_inl = inl
                    best_gi = gi

        err = float(hav(qlat, qlon, gal_lats[best_gi], gal_lons[best_gi]))
        errors.append(err)
        inliers.append(max(best_inl, 0))
        if (i + 1) % 10 == 0 or i == len(q_data) - 1:
            print(f"  [{i+1:02d}/{len(q_data)}] frame={fidx} alt={alt_m:.0f}m | hata={err:6.1f} m | inlier={best_inl}", flush=True)

    errors = np.array(errors)
    inliers = np.array(inliers)
    print(f"\n=== 3 EYLUL FPV (ILERI BAKAN) <-> UYDU HARITASI SONUCU ({len(q_data)} kare) ===")
    print(f"[TUM KARELER] Medyan: {np.median(errors):6.1f} m | Ort: {np.mean(errors):6.1f} m | <100m: %{np.mean(errors<=100)*100:4.1f} | <200m: %{np.mean(errors<=200)*100:4.1f} | Ort inlier: {np.mean(inliers):.1f}")
    for thr in [15, 20, 25]:
        m = inliers >= thr
        if m.sum() == 0:
            print(f"[inl>={thr:2d}] Kilit: 0/{len(q_data)}")
            continue
        em = errors[m]
        print(f"[inl>={thr:2d}] Kilit: {m.sum():2d}/{len(q_data)} (%{m.mean()*100:4.1f}) | Medyan: {np.median(em):6.1f} m | <100m: %{np.mean(em<=100)*100:4.1f}")


if __name__ == "__main__":
    main()
