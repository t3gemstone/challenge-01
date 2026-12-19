#!/usr/bin/env python3
"""SHS-VisNav — T3-GEM-O1 Gercek Zamanli Ucus Kaydedici (IMX708/C920 + ICM-20948 IMU + TIDL INT8 XFeat).

2-thread mimarisi:
  - Ana thread (8 FPS): Canli kamera karesi + 100 Hz IMU + son Sanal GPS/Kalman durumunu
    birleştirip akici 1280x640 `canli_demo.mp4` kaydeder (NPU aramasindan etkilenmez).
  - Arka plan NPU thread'i: Tek oturumda TIDLExecutionProvider + MNN + RANSAC + 2B Kalman
    calistirir ve her konum guncellemesini `telemetri.csv`'ye yazar.

Komutla baslatilir (`sudo ucus-baslat`), komutla guvenle kapatilir (`sudo ucus-durdur`).
"""
from __future__ import annotations

import argparse
import ctypes
import csv
import glob
import json
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visloc_xfeat import (  # noqa: E402
    KalmanTakip2B,
    XFeatCikarici,
    eslestir_ve_konumla,
    haversine_m,
    xfeat_oturum_olustur,
)

DUR = False


def _on_signal(signum, frame):
    global DUR
    DUR = True


class ImuOkuyucu:
    """libshs_imu.so uzerinden 100 Hz ICM-20948 + AK09916 pusula okur (yoksa sessizce None doner)."""

    def __init__(self, lib_yolu: str = "/usr/local/lib/libshs_imu.so", spi_dev: str = "/dev/spidev0.3"):
        self.lib = None
        self.aktif = False
        if not os.path.isfile(lib_yolu):
            return
        try:
            lib = ctypes.CDLL(lib_yolu)
            lib.shs_imu_baslat.argtypes = [ctypes.c_char_p]
            lib.shs_imu_baslat.restype = ctypes.c_int
            lib.shs_imu_oku.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)]
            lib.shs_imu_oku.restype = ctypes.c_int
            lib.shs_imu_kapat.argtypes = []
            if lib.shs_imu_baslat(spi_dev.encode()) == 0:
                self.lib = lib
                self.aktif = True
        except Exception as e:
            print(f"[IMU] Baslatilamadi (pusulasiz devam): {e}", flush=True)

    def oku(self) -> dict | None:
        if not self.aktif or self.lib is None:
            return None
        arr = (ctypes.c_float * 7)()
        tm = ctypes.c_double(0.0)
        if self.lib.shs_imu_oku(arr, ctypes.byref(tm)) != 0:
            return None
        return {
            "roll": float(arr[0]),
            "pitch": float(arr[1]),
            "yaw": float(arr[2]),
            "heading": float(arr[3]),
            "gx": float(arr[4]),
            "gy": float(arr[5]),
            "gz": float(arr[6]),
            "t_mono": float(tm.value),
        }

    def kapat(self):
        if self.aktif and self.lib is not None:
            self.lib.shs_imu_kapat()
            self.aktif = False


def latlon_to_px(lat: float, lon: float, meta: dict) -> tuple[float, float]:
    px = (lon - meta["lon_w"]) / (meta["lon_e"] - meta["lon_w"]) * meta["w"]
    py = (meta["lat_n"] - lat) / (meta["lat_n"] - meta["lat_s"]) * meta["h"]
    return px, py


def rotate_crop_256(img_sq: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-3:
        return cv2.resize(img_sq, (256, 256), interpolation=cv2.INTER_AREA)
    h, w = img_sq.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rot = cv2.warpAffine(img_sq, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    return cv2.resize(rot, (256, 256), interpolation=cv2.INTER_AREA)


def harita_db_yukle_veya_olustur(saha_dir: Path, cikarici: XFeatCikarici, top_k: int = 320):
    meta = json.loads((saha_dir / "meta.json").read_text(encoding="utf-8"))
    fast_path = saha_dir / f"db_xfeat_k{top_k}_fast.npz"
    m640_path = saha_dir / "mosaic_640.jpg"
    db = []
    t0 = time.time()
    if fast_path.is_file():
        mosaic = cv2.imread(str(m640_path)) if m640_path.is_file() else cv2.resize(
            cv2.imread(str(saha_dir / "mosaic.jpg")), (640, 640), interpolation=cv2.INTER_AREA
        )
        z = np.load(fast_path, allow_pickle=False)
        lats, lons, scales, counts = z["lat"], z["lon"], z["scale_m"], z["counts"]
        pts_flat = z["pts"].astype(np.float32)
        des_flat = z["des"].astype(np.float32) * (1.0 / 127.0)
        off = 0
        for i in range(len(lats)):
            c = int(counts[i])
            db.append({
                "lat": float(lats[i]),
                "lon": float(lons[i]),
                "scale_m": float(scales[i]),
                "pts": pts_flat[off:off + c],
                "des": des_flat[off:off + c],
            })
            off += c
        print(f"[DB] {len(db)} karo hizli onbellekten {time.time()-t0:.2f} sn'de yuklendi.", flush=True)
        return mosaic, meta, db

    mosaic = cv2.imread(str(saha_dir / "mosaic.jpg"))
    db_path = saha_dir / f"db_xfeat_k{top_k}.npz"
    if db_path.is_file():
        z = np.load(db_path, allow_pickle=True)
        lats, lons, scales = z["lat"], z["lon"], z["scale_m"]
        pts_arr, des_arr = z["pts"], z["des"]
        for i in range(len(lats)):
            db.append({
                "lat": float(lats[i]),
                "lon": float(lons[i]),
                "scale_m": float(scales[i]),
                "pts": pts_arr[i],
                "des": des_arr[i],
            })
        print(f"[DB] {len(db)} karo onbellekten {time.time()-t0:.2f} sn'de yuklendi.", flush=True)
        return mosaic, meta, db

    for patch_m in (72.0, 108.0):
        patch_px = int(round(patch_m / meta["mpp"]))
        stride_px = int(round(patch_px * 0.55))
        for y in range(0, meta["h"] - patch_px, stride_px):
            for x in range(0, meta["w"] - patch_px, stride_px):
                crop = mosaic[y:y + patch_px, x:x + patch_px]
                crop256 = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
                pts, des, _ = cikarici.cikar(crop256)
                if len(pts) < 20:
                    continue
                cx, cy = x + patch_px / 2.0, y + patch_px / 2.0
                lon = meta["lon_w"] + (cx / meta["w"]) * (meta["lon_e"] - meta["lon_w"])
                lat = meta["lat_n"] - (cy / meta["h"]) * (meta["lat_n"] - meta["lat_s"])
                db.append({"lat": lat, "lon": lon, "scale_m": patch_m, "pts": pts, "des": des})
    print(f"[DB] {len(db)} karo kart NPU'sunda {time.time()-t0:.1f} sn'de indekslendi.", flush=True)
    return mosaic, meta, db


def main():
    global DUR
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    ap = argparse.ArgumentParser(description="SHS-VisNav gercek zamanli ucus kaydedici (8 FPS video + arka plan NPU)")
    ap.add_argument("--saha", default="/home/gemstone/saha_test", help="mosaic_640.jpg, meta.json ve db klasoru")
    ap.add_argument("--model", default="/home/gemstone/tidl_test", help="xfeat_tidl_256.onnx ve artifacts_xfeat_int8 klasoru")
    ap.add_argument("--kaynak", default="c920", help="'c920' (/dev/shm/c920_latest.jpg) veya kareler klasoru")
    ap.add_argument("--cikti-kok", default="/home/gemstone/ucus_kayitlari")
    ap.add_argument("--top-k", type=int, default=320)
    ap.add_argument("--guven-esigi", type=int, default=20)
    ap.add_argument("--video-fps", type=float, default=8.0, help="Canli HUD video kayit hizi (FPS)")
    ap.add_argument("--parca-sn", type=float, default=120.0, help="Her N saniyede guvenli MP4 parcasi kapat/ac (0 = tek dosya)")
    ap.add_argument("--maks-yatis", type=float, default=180.0, help="Yatis siniri (180 = kapali)")
    ap.add_argument("--maks-sn", type=float, default=0.0, help=">0 ise bu sure sonunda otomatik dur")
    ap.add_argument("--imu-yok", action="store_true")
    args = ap.parse_args()

    ts_tag = datetime.now().strftime("ucus_%Y%m%d_%H%M%S")
    out_dir = Path(args.cikti_kok) / ts_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[UCUS] Kayit klasoru: {out_dir}", flush=True)

    sess, saglayici = xfeat_oturum_olustur(args.model, "otomatik")
    cikarici = XFeatCikarici(sess, top_k=args.top_k, nms_k=3, skor_esigi=0.04)
    print(f"[MODEL] Saglayici: {saglayici} | top_k={args.top_k} | video_fps={args.video_fps}", flush=True)

    mosaic, meta, db = harita_db_yukle_veya_olustur(Path(args.saha), cikarici, top_k=args.top_k)
    imu = ImuOkuyucu() if not args.imu_yok else None
    print(f"[IMU] Aktif: {bool(imu and imu.aktif)}", flush=True)

    hx, hy = latlon_to_px(meta["home_lat"], meta["home_lon"], meta)
    map_base = cv2.resize(mosaic, (640, 640), interpolation=cv2.INTER_AREA)
    sx, sy = 640.0 / meta["w"], 640.0 / meta["h"]

    parca_no = 1
    def _yeni_vid(no: int):
        ad = f"canli_demo_{no:03d}.mp4" if args.parca_sn > 0 else "canli_demo.mp4"
        return cv2.VideoWriter(str(out_dir / ad), cv2.VideoWriter_fourcc(*"mp4v"), args.video_fps, (1280, 640))

    vid = _yeni_vid(parca_no)
    t_parca = time.time()
    csv_f = open(out_dir / "telemetri.csv", "w", newline="", encoding="utf-8")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["t_s", "roll", "pitch", "yaw", "heading", "kilitli", "inlier", "lat_est", "lon_est", "npu_ms", "esl_ms"])

    # Paylasilan durum (ana video thread'i <-> arka plan NPU thread'i)
    kilit_lock = threading.Lock()
    durum = {
        "sq512": None,
        "sq_id": 0,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "hdg": 0.0,
        "lat": meta["home_lat"],
        "lon": meta["home_lon"],
        "kilitli": False,
        "inlier": 0,
        "npu_ms": 0.0,
        "esl_ms": 0.0,
        "trail_raw": [],
        "trail_kf": [latlon_to_px(meta["home_lat"], meta["home_lon"], meta)],
        "n_esl": 0,
        "n_kilit": 0,
    }

    t_bas = time.time()

    def npu_worker():
        kf = KalmanTakip2B(meta["home_lat"], meta["home_lon"])
        son_islenen_id = -1
        son_aci = 0.0
        kayip_sayac = 0
        t_onceki = time.time()

        while not DUR:
            with kilit_lock:
                sq_id = durum["sq_id"]
                sq512 = durum["sq512"]
                roll, pitch, yaw, hdg = durum["roll"], durum["pitch"], durum["yaw"], durum["hdg"]

            if sq512 is None or sq_id == son_islenen_id:
                time.sleep(0.02)
                continue
            son_islenen_id = sq_id

            t_w0 = time.perf_counter()
            now = time.time()
            dt = max(0.05, min(2.0, now - t_onceki))
            t_onceki = now
            lat_pred, lon_pred = kf.tahmin(dt)

            if args.maks_yatis < 179.0 and (abs(roll) > args.maks_yatis or abs(pitch) > args.maks_yatis):
                esl = {"inlier": 0, "lat": None, "lon": None, "aci": hdg}
                npu_ms = 0.0
            else:
                # 4 ana yon (0/90/180/270) hizli ilk kilit; kilitliyken son aci etrafinda +-45 deg
                if not kf.kilitli_basladi or kayip_sayac >= 3:
                    acilar = [0.0, 90.0, 180.0, 270.0]
                else:
                    acilar = [(son_aci + d) % 360.0 for d in (-45.0, 0.0, 45.0)]

                q_rotlar, npu_ms_list = [], []
                for aci in acilar:
                    qp, qd, nms = cikarici.cikar(rotate_crop_256(sq512, aci))
                    npu_ms_list.append(nms)
                    q_rotlar.append((aci, qp, qd))
                npu_ms = float(np.mean(npu_ms_list))

                r_m = 140.0 if (kf.kilitli_basladi and kayip_sayac < 3) else 550.0
                adaylar = [c for c in db if haversine_m(lat_pred, lon_pred, c["lat"], c["lon"]) <= r_m]
                if not adaylar:
                    adaylar = db
                esl = eslestir_ve_konumla(
                    q_rotlar, adaylar, cos_esigi=0.76, ransac_top_k=6,
                    kaba_k=140 if len(adaylar) > 24 else 0,
                )

            kilitli = esl["inlier"] >= args.guven_esigi and esl["lat"] is not None
            if kilitli:
                kayip_sayac = 0
                son_aci = esl["aci"]
                lat_cur, lon_cur = kf.guncelle(esl["lat"], esl["lon"], esl["inlier"])
            else:
                kayip_sayac += 1
                lat_cur, lon_cur = lat_pred, lon_pred

            esl_ms = (time.perf_counter() - t_w0) * 1000.0
            gecen = time.time() - t_bas
            cur_px = latlon_to_px(lat_cur, lon_cur, meta)

            with kilit_lock:
                durum["lat"] = lat_cur
                durum["lon"] = lon_cur
                durum["kilitli"] = kilitli
                durum["inlier"] = esl["inlier"]
                durum["npu_ms"] = npu_ms
                durum["esl_ms"] = esl_ms
                durum["n_esl"] += 1
                if kilitli:
                    durum["n_kilit"] += 1
                    durum["trail_raw"].append(latlon_to_px(esl["lat"], esl["lon"], meta))
                durum["trail_kf"].append(cur_px)
                n_esl = durum["n_esl"]

            csv_w.writerow([
                round(gecen, 2), round(roll, 2), round(pitch, 2), round(yaw, 2), round(hdg, 1),
                int(kilitli), esl["inlier"], f"{lat_cur:.6f}", f"{lon_cur:.6f}",
                round(npu_ms, 2), round(esl_ms, 1),
            ])
            if n_esl % 5 == 0:
                csv_f.flush()
            if n_esl == 1 or n_esl % 5 == 0:
                print(
                    f"  [esl={n_esl:04d} t={gecen:5.1f}s] kilit={int(kilitli)} inl={esl['inlier']:2d} "
                    f"npu={npu_ms:.1f}ms esl={esl_ms:.0f}ms",
                    flush=True,
                )

    worker = threading.Thread(target=npu_worker, daemon=True)
    worker.start()

    kare_listesi = sorted(glob.glob(str(Path(args.kaynak) / "*.jpg"))) if args.kaynak != "c920" else None
    kare_idx = 0
    periyot = 1.0 / max(1.0, args.video_fps)
    n_vid = 0
    son_kare = None

    try:
        while not DUR:
            t_loop = time.perf_counter()
            gecen = time.time() - t_bas
            if args.maks_sn > 0 and gecen >= args.maks_sn:
                DUR = True
                break

            frame = None
            if kare_listesi is not None:
                if kare_idx >= len(kare_listesi):
                    DUR = True
                    break
                frame = cv2.imread(kare_listesi[kare_idx])
                kare_idx += 1
            else:
                if os.path.isfile("/dev/shm/c920_latest.jpg"):
                    frame = cv2.imread("/dev/shm/c920_latest.jpg")

            if frame is None:
                if son_kare is None:
                    time.sleep(0.03)
                    continue
                frame = son_kare
            else:
                son_kare = frame

            imu_d = imu.oku() if (imu and imu.aktif) else None
            roll = imu_d["roll"] if imu_d else 0.0
            pitch = imu_d["pitch"] if imu_d else 0.0
            yaw = imu_d["yaw"] if imu_d else 0.0
            hdg = imu_d["heading"] if imu_d else 0.0

            h, w = frame.shape[:2]
            m = min(h, w)
            sq = frame[(h - m) // 2:(h + m) // 2, (w - m) // 2:(w + m) // 2]
            sq512 = cv2.resize(sq, (512, 512), interpolation=cv2.INTER_AREA)

            with kilit_lock:
                durum["sq512"] = sq512
                durum["sq_id"] += 1
                durum["roll"], durum["pitch"], durum["yaw"], durum["hdg"] = roll, pitch, yaw, hdg
                lat_cur, lon_cur = durum["lat"], durum["lon"]
                kilitli, inl = durum["kilitli"], durum["inlier"]
                npu_ms, esl_ms = durum["npu_ms"], durum["esl_ms"]
                tr_raw = list(durum["trail_raw"][-300:])
                tr_kf = list(durum["trail_kf"][-600:])

            # Canli 8 FPS yan yana HUD + uydu haritasi
            left = cv2.resize(sq512, (640, 640), interpolation=cv2.INTER_AREA)
            renk = (0, 230, 0) if kilitli else (0, 160, 255)
            d_txt = f"KILITLI | inl={inl}" if kilitli else f"KALMAN | inl={inl}"
            cv2.rectangle(left, (0, 0), (640, 88), (15, 15, 15), -1)
            cv2.putText(left, f"t={gecen:5.1f}s | {d_txt} | NPU={npu_ms:.1f}ms", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, renk, 2)
            cv2.putText(left, f"GPS: {lat_cur:.6f}, {lon_cur:.6f}", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1)
            cv2.putText(left, f"IMU R={roll:+.1f} P={pitch:+.1f} HDG={hdg:.0f} | esl={esl_ms:.0f}ms", (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 220, 255), 1)

            right = map_base.copy()
            cv2.drawMarker(right, (int(hx * sx), int(hy * sy)), (255, 180, 0), cv2.MARKER_CROSS, 16, 2)
            for rx, ry in tr_raw:
                cv2.circle(right, (int(rx * sx), int(ry * sy)), 3, (0, 230, 255), -1)
            if len(tr_kf) >= 2:
                pts_l = np.array([[int(px * sx), int(py * sy)] for px, py in tr_kf], dtype=np.int32)
                cv2.polylines(right, [pts_l], False, (0, 255, 80), 2)
            cur_px = tr_kf[-1]
            cv2.circle(right, (int(cur_px[0] * sx), int(cur_px[1] * sy)), 7, (0, 0, 255), -1)
            cv2.circle(right, (int(cur_px[0] * sx), int(cur_px[1] * sy)), 9, (255, 255, 255), 2)
            vid.write(np.hstack([left, right]))
            n_vid += 1

            # Her parca_sn saniyede MP4'u guvenle kapatip yeni parcaya gec (pil erken sokulurse onceki parcalar saglam kalir)
            if args.parca_sn > 0 and (time.time() - t_parca) >= args.parca_sn:
                vid.release()
                csv_f.flush()
                os.sync()
                parca_no += 1
                vid = _yeni_vid(parca_no)
                t_parca = time.time()
                print(f"[UCUS] Parca {parca_no - 1:03d} diske yazildi (sync), parca {parca_no:03d} basladi.", flush=True)

            uyku = periyot - (time.perf_counter() - t_loop)
            if uyku > 0.002:
                time.sleep(uyku)
    finally:
        DUR = True
        worker.join(timeout=5.0)
        vid.release()
        csv_f.flush()
        csv_f.close()
        if imu:
            imu.kapat()
        os.sync()
        print(
            f"[UCUS] Guvenle kapatildi: {n_vid} video karesi ({args.video_fps:.0f} FPS, {parca_no} parca), "
            f"{durum['n_esl']} eslestirme, {durum['n_kilit']} kilit -> {out_dir}",
            flush=True,
        )


if __name__ == "__main__":
    main()
