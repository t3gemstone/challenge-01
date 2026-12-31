"""
XFeat + RANSAC Homografi Merkez Projeksiyonu + Guven Kapisi Testi (Bolge 10 - Tum 132 kare)
Yalnizca CPU (2 thread, GPU=0) - sifir isinma riski.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

CACHE = Path(r"C:\Users\enim_\visloc_yerel\cache_v2")


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main():
    t0 = time.time()
    xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=512, trust_repo=True)
    xfeat.dev = torch.device("cpu")
    xfeat.net = xfeat.net.to("cpu")
    xfeat.eval()

    pairs = pd.read_csv(CACHE / "pairs_index.csv", dtype={"region": str})
    gal = pd.read_csv(CACHE / "gallery_index.csv", dtype={"region": str})

    q_df = pairs[(pairs.split == "test") & (pairs.region == "10")].sort_values("filename").reset_index(drop=True)
    g_df = gal[(gal.region == "10") & (gal.scale_m == 250)].reset_index(drop=True)
    mpp = 250.0 / 256.0  # metre/piksel

    print(f"[1] Bolge 10: {len(q_df)} sorgu, {len(g_df)} galeri karosu (scale=250m, mpp={mpp:.3f})", flush=True)
    t_g = time.time()
    g_feats = []
    for p in g_df["sat_path"]:
        im = cv2.imread(str(CACHE / p))
        out = xfeat.detectAndCompute(im, top_k=512)[0]
        g_feats.append((out["keypoints"].cpu().numpy(), out["descriptors"].cpu().numpy()))
    print(f"[2] Galeri ozellikleri hazir ({time.time() - t_g:.1f} sn)", flush=True)

    rng = np.random.default_rng(42)
    err_tile_list = []
    err_homo_list = []
    inlier_list = []

    t_q = time.time()
    for qi in range(len(q_df)):
        row = q_df.iloc[qi]
        q_im = cv2.imread(str(CACHE / row["drone_path"]))
        qlat, qlon = float(row["lat"]), float(row["lon"])

        # 4 yonlu XFeat
        q_rots = []
        for k in range(4):
            rot_im = np.rot90(q_im, k).copy()
            out = xfeat.detectAndCompute(rot_im, top_k=512)[0]
            q_rots.append((out["keypoints"].cpu().numpy(), out["descriptors"].cpu().numpy()))

        # ±250 m on bilgili adaylar
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, 125.0)
        pla = qlat + r * np.cos(a) / 111320.0
        plo = qlon + r * np.sin(a) / (111320.0 * math.cos(math.radians(qlat)))
        cand_local = np.nonzero(hav(pla, plo, g_df.lat.values, g_df.lon.values) <= 250.0)[0]

        best_inl = -1
        best_gi = cand_local[0]
        best_H = None

        for gi in cand_local:
            gk, gd = g_feats[gi]
            if len(gd) < 8:
                continue
            for qk, qd in q_rots:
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
                    pts1 = qk[mutual]
                    pts2 = gk[i2j[mutual]]
                    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
                    if H is not None and mask is not None:
                        inl = int(mask.sum())
                        if inl > best_inl:
                            best_inl = inl
                            best_gi = gi
                            best_H = H

        glat = float(g_df.lat.values[best_gi])
        glon = float(g_df.lon.values[best_gi])
        err_tile = float(hav(qlat, qlon, glat, glon))

        # Homografi merkez projeksiyonu: drone merkezi (128, 128) -> uydu pikseli (sx, sy)
        pred_lat, pred_lon = glat, glon
        if best_H is not None:
            pt = np.array([[[128.0, 128.0]]], dtype=np.float32)
            proj = cv2.perspectiveTransform(pt, best_H)[0, 0]
            dx_px = float(proj[0] - 128.0)
            dy_px = float(proj[1] - 128.0)
            east_m = dx_px * mpp
            north_m = -dy_px * mpp
            # Makul sinir kontrolu (karo ici / yakin cevre)
            if abs(east_m) <= 150.0 and abs(north_m) <= 150.0:
                pred_lat = glat + north_m / 111320.0
                pred_lon = glon + east_m / (111320.0 * math.cos(math.radians(glat)))

        err_homo = float(hav(qlat, qlon, pred_lat, pred_lon))
        err_tile_list.append(err_tile)
        err_homo_list.append(err_homo)
        inlier_list.append(max(best_inl, 0))
        if (qi + 1) % 25 == 0 or qi == len(q_df) - 1:
            print(f"    Ilerleme: {qi+1}/{len(q_df)} ({time.time()-t_q:.0f} sn) | son: tile={err_tile:.1f}m -> homo={err_homo:.1f}m (inl={best_inl})", flush=True)

    err_tile = np.array(err_tile_list)
    err_homo = np.array(err_homo_list)
    inliers = np.array(inlier_list)
    dt = time.time() - t_q

    print(f"\n=== XFEAT + HOMOGRAFI — BOLGE 10 TUMU ({len(q_df)} kare, {dt:.1f} sn) ===")
    print(f"[KAPISIZ — Karo Merkezi]  Medyan: {np.median(err_tile):5.1f} m | <25m: %{np.mean(err_tile<=25)*100:4.1f} | <50m: %{np.mean(err_tile<=50)*100:4.1f} | <100m: %{np.mean(err_tile<=100)*100:4.1f}")
    print(f"[KAPISIZ — Homografi]     Medyan: {np.median(err_homo):5.1f} m | <25m: %{np.mean(err_homo<=25)*100:4.1f} | <50m: %{np.mean(err_homo<=50)*100:4.1f} | <100m: %{np.mean(err_homo<=100)*100:4.1f}")
    for thr in [20, 25, 30, 35]:
        m = inliers >= thr
        if m.sum() == 0:
            continue
        eh = err_homo[m]
        print(
            f"[GUVEN KAPISI inl>={thr:2d}]   Kilit: {m.sum():3d}/{len(q_df)} (%{m.mean()*100:4.1f}) | "
            f"Medyan: {np.median(eh):5.1f} m | Ort: {np.mean(eh):5.1f} m | "
            f"<15m: %{np.mean(eh<=15)*100:4.1f} | <25m: %{np.mean(eh<=25)*100:4.1f} | <50m: %{np.mean(eh<=50)*100:4.1f}"
        )


if __name__ == "__main__":
    main()
