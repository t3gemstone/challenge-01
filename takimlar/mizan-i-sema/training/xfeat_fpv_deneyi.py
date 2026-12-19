"""
Gercek FPV Ucus Videolarinda Capraz-Gun (2 Eylul -> 3 Eylul) XFeat GPS Tahmini Deneyi
- Veritabani: raw_20260902_110121.mp4 (2 Eylul, ~250 havada kare, alt >= 25 m)
- Sorgu     : raw_20260903_113543.mp4 (3 Eylul — farkli gun, 60 havada kare)
- GPS on bilgisi YOK (tam kuresel arama) — gercek GPS CSV ile metre hatasi olculur.
- Hafif GPU (tek kare, torch.no_grad, kisa sureli) — isinma yok.
"""
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

LOGS = Path(r"C:\Users\enim_\OneDrive\Desktop\new_sim3\Drones of War Teknofest\src\logs")
SYNC = Path(r"c:\Users\enim_\OneDrive\Desktop\SHSv2\01_Goruntu_Gudum\gemstone\veri\fpv_senkron")

VID_DB = LOGS / "raw_20260902_110121.mp4"
CSV_DB = SYNC / "raw_20260902_110121_gps.csv"

VID_Q = LOGS / "raw_20260903_113543.mp4"
CSV_Q = SYNC / "raw_20260903_113543_gps.csv"

W_IN, H_IN = 320, 256  # 720x576 (5:4) en-boy oranini korur


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def extract_frames_xfeat(vid_path: Path, csv_path: Path, n_samples: int, xfeat, label: str):
    df = pd.read_csv(csv_path)
    air = df[df["alt_m"] >= 25.0].reset_index(drop=True)
    idx_sel = np.linspace(0, len(air) - 1, min(n_samples, len(air)), dtype=int)
    sub = air.iloc[idx_sel].reset_index(drop=True)

    cap = cv2.VideoCapture(str(vid_path))
    feats = []
    meta = []
    t0 = time.time()
    for _, row in sub.iterrows():
        fidx = int(row["video_frame_idx"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None or frame.mean() < 20.0:
            continue
        im = cv2.resize(frame, (W_IN, H_IN), interpolation=cv2.INTER_AREA)
        with torch.no_grad():
            out = xfeat.detectAndCompute(im, top_k=512)[0]
        kp = out["keypoints"].detach().cpu().numpy()
        desc = out["descriptors"].detach().cpu().numpy()
        if len(desc) < 16:
            continue
        feats.append((kp, desc))
        meta.append({
            "frame": fidx,
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "alt_m": float(row["alt_m"]),
            "yaw_deg": float(row["yaw_deg"]),
        })
    cap.release()
    print(f"[{label}] {len(meta)}/{len(sub)} kare cikarildi ({time.time() - t0:.1f} sn)", flush=True)
    return feats, pd.DataFrame(meta)


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[XFeat] Yukleniyor (device={dev})...", flush=True)
    xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=512, trust_repo=True)
    xfeat.dev = torch.device(dev)
    xfeat.net = xfeat.net.to(dev).eval()

    db_feats, db_df = extract_frames_xfeat(VID_DB, CSV_DB, n_samples=250, xfeat=xfeat, label="DB 02.09")
    q_feats, q_df = extract_frames_xfeat(VID_Q, CSV_Q, n_samples=60, xfeat=xfeat, label="SORGU 03.09")

    # GPU bellegini hemen bosalt; eslestirme hafif numpy/CPU'da
    del xfeat
    if dev == "cuda":
        torch.cuda.empty_cache()

    errors = []
    inliers = []
    t_m = time.time()

    for qi in range(len(q_df)):
        qk, qd = q_feats[qi]
        qlat, qlon = q_df.iloc[qi]["lat"], q_df.iloc[qi]["lon"]

        best_inl = -1
        best_di = 0
        for di in range(len(db_df)):
            dk, dd = db_feats[di]
            sim = qd @ dd.T
            i2j = np.argmax(sim, axis=1)
            j2i = np.argmax(sim, axis=0)
            idx_q = np.arange(len(qd))
            mutual = (j2i[i2j] == idx_q) & (sim[idx_q, i2j] > 0.78)
            n_m = int(mutual.sum())
            if n_m <= best_inl:
                continue
            if n_m >= 8:
                pts1 = qk[mutual]
                pts2 = dk[i2j[mutual]]
                _, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
                inl = int(mask.sum()) if mask is not None else 0
            else:
                inl = n_m
            if inl > best_inl:
                best_inl = inl
                best_di = di

        err = float(hav(qlat, qlon, db_df.iloc[best_di]["lat"], db_df.iloc[best_di]["lon"]))
        errors.append(err)
        inliers.append(max(best_inl, 0))

    errors = np.array(errors)
    inliers = np.array(inliers)
    print(f"\n=== GERCEK FPV CAPRAZ-GUN (02.09 -> 03.09) XFEAT SONUCU ({len(q_df)} sorgu, {time.time() - t_m:.1f} sn) ===")
    print(f"[KAPISIZ — Tum Kareler]   Medyan: {np.median(errors):5.1f} m | Ort: {np.mean(errors):5.1f} m | <25m: %{np.mean(errors<=25)*100:4.1f} | <50m: %{np.mean(errors<=50)*100:4.1f} | <100m: %{np.mean(errors<=100)*100:4.1f}")
    for thr in [20, 25, 30, 40]:
        m = inliers >= thr
        if m.sum() == 0:
            continue
        em = errors[m]
        print(
            f"[GUVEN KAPISI inl>={thr:2d}]   Kilit: {m.sum():2d}/{len(q_df)} (%{m.mean()*100:4.1f}) | "
            f"Medyan: {np.median(em):5.1f} m | Ort: {np.mean(em):5.1f} m | "
            f"<25m: %{np.mean(em<=25)*100:4.1f} | <50m: %{np.mean(em<=50)*100:4.1f} | <100m: %{np.mean(em<=100)*100:4.1f}"
        )


if __name__ == "__main__":
    main()
