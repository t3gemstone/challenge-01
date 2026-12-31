#!/usr/bin/env python3
"""SHS-VisNav — T3-GEM-O1 Ucus Oncesi Bastan Sona Yer Testi.

Tek komutla (`sudo yer-testi`) ucus oncesi 7 kritik alt sistemi dogrular:
  1. Sistem, disk, RAM, sicaklik ve fan
  2. CSI IMX708 kamera + TI VPAC donanim ISP (tiovxisp) canli kare cekimi
  3. ICM-20948 9-eksen IMU + AK09916 pusula canli okuma
  4. TI AM67A C7x+MMA TIDL INT8 NPU XFeat cikarim hizi ve cikti dogrulamasi
  5. Cevrimdisi uydu haritasi hizli onbellegi (1300 karo) yukleme testi
  6. Gercek saha karesiyle uctan uca RANSAC konum kilidi (Sanal GPS testi)
  7. Ucus kayit klasoru ve ucus komutlari (ucus-baslat / ucus-durdur / ucus-sonraki-acilista)
"""
from __future__ import annotations

import ctypes
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/gemstone/shs_ucus")
from visloc_xfeat import (  # noqa: E402
    XFeatCikarici,
    eslestir_ve_konumla,
    haversine_m,
    xfeat_oturum_olustur,
)


def _sonuc_yaz(no: int, baslik: str, ok: bool, detay: str):
    etiket = "PASS" if ok else "FAIL"
    print(f"[{etiket}] {no}/7 {baslik:<28} | {detay}", flush=True)
    return ok


def test_1_sistem() -> bool:
    disk = shutil.disk_usage("/home/gemstone")
    bos_gb = disk.free / (1024 ** 3)
    temps = []
    for f in sorted(glob.glob("/sys/class/thermal/thermal_zone*/temp")):
        try:
            temps.append(int(Path(f).read_text().strip()) / 1000.0)
        except Exception:
            pass
    maks_t = max(temps) if temps else 0.0
    try:
        fan_rpm = int(Path("/sys/class/hwmon/hwmon0/fan1_input").read_text().strip())
    except Exception:
        fan_rpm = -1
    mem_avail_mb = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            mem_avail_mb = int(line.split()[1]) // 1024
            break
    ok = (bos_gb >= 2.0) and (maks_t < 75.0) and (mem_avail_mb >= 500)
    return _sonuc_yaz(
        1, "Sistem / Disk / Sicaklik", ok,
        f"Bos={bos_gb:.1f}GB | RAM={mem_avail_mb}MB | T={maks_t:.1f}C | Fan={fan_rpm} RPM",
    )


def test_2_kamera() -> bool:
    cam_dev = "/dev/video-imx708-cam0"
    if not os.path.exists(cam_dev):
        return _sonuc_yaz(2, "CSI IMX708 + tiovxisp", False, f"{cam_dev} bulunamadi")

    out_jpg = "/tmp/yer_testi_kamera.jpg"
    if os.path.exists(out_jpg):
        os.remove(out_jpg)
    cmd = [
        "gst-launch-1.0", "-q", "-e",
        "v4l2src", f"device={cam_dev}", "io-mode=dmabuf-import", "num-buffers=45", "!",
        "queue", "leaky=2", "!",
        "video/x-bayer,width=1536,height=864,format=rggb10,framerate=60/1", "!",
        "tiovxisp", "sensor-name=imx708",
        "dcc-isp-file=/opt/imaging/imx708/linear/dcc_viss.bin", "format-msb=9",
        "sink_0::dcc-2a-file=/opt/imaging/imx708/linear/dcc_2a.bin",
        "sink_0::device=/dev/v4l-imx708-subdev0", "!",
        "video/x-raw,format=NV12", "!", "tiovxmultiscaler", "!",
        "video/x-raw,format=NV12,width=640,height=360", "!",
        "jpegenc", "quality=85", "!",
        "multifilesink", f"location={out_jpg}", "max-files=1",
    ]
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=20)
    sure = time.time() - t0
    im = cv2.imread(out_jpg) if os.path.isfile(out_jpg) else None
    if p.returncode != 0 or im is None:
        return _sonuc_yaz(2, "CSI IMX708 + tiovxisp", False, f"GStreamer rc={p.returncode}")
    ort_parlak = float(im.mean())
    ok = (im.shape[:2] == (360, 640)) and (ort_parlak > 5.0)
    return _sonuc_yaz(
        2, "CSI IMX708 + tiovxisp", ok,
        f"{im.shape[1]}x{im.shape[0]} | parlaklik={ort_parlak:.1f} | {sure:.1f}s -> {out_jpg}",
    )


def test_3_imu() -> bool:
    lib_yolu = "/usr/local/lib/libshs_imu.so"
    if not os.path.isfile(lib_yolu):
        return _sonuc_yaz(3, "ICM-20948 IMU + Pusula", False, f"{lib_yolu} yok")
    try:
        lib = ctypes.CDLL(lib_yolu)
        lib.shs_imu_baslat.argtypes = [ctypes.c_char_p]
        lib.shs_imu_baslat.restype = ctypes.c_int
        lib.shs_imu_oku.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)]
        lib.shs_imu_oku.restype = ctypes.c_int
        lib.shs_imu_kapat.argtypes = []
        if lib.shs_imu_baslat(b"/dev/spidev0.3") != 0:
            return _sonuc_yaz(3, "ICM-20948 IMU + Pusula", False, "SPI baslatilamadi")
        time.sleep(0.25)
        arr = (ctypes.c_float * 7)()
        tm = ctypes.c_double(0.0)
        rc = lib.shs_imu_oku(arr, ctypes.byref(tm))
        lib.shs_imu_kapat()
        if rc != 0:
            return _sonuc_yaz(3, "ICM-20948 IMU + Pusula", False, "IMU verisi okunamadi")
        r, p, y, hdg = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
        return _sonuc_yaz(
            3, "ICM-20948 IMU + Pusula", True,
            f"Roll={r:+.1f} Pitch={p:+.1f} Yaw={y:+.1f} Heading={hdg:.1f} deg",
        )
    except Exception as e:
        return _sonuc_yaz(3, "ICM-20948 IMU + Pusula", False, str(e))


def test_4_npu():
    t0 = time.time()
    sess, prov = xfeat_oturum_olustur("/home/gemstone/tidl_test", "otomatik")
    cikarici = XFeatCikarici(sess, top_k=320, nms_k=3, skor_esigi=0.04)
    im = cv2.imread("/tmp/yer_testi_kamera.jpg")
    if im is None:
        im = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    else:
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    # 2 isinma + 10 olcum
    for _ in range(2):
        cikarici.cikar(im)
    sureler = []
    pts_n = 0
    for _ in range(10):
        pts, _, ms = cikarici.cikar(im)
        sureler.append(ms)
        pts_n = len(pts)
    ort_ms = float(np.mean(sureler))
    ok = (prov == "TIDLExecutionProvider") and (ort_ms < 15.0)
    passed = _sonuc_yaz(
        4, "C7x+MMA TIDL INT8 NPU", ok,
        f"{prov} | {ort_ms:.2f} ms ({1000.0/ort_ms:.0f} FPS) | kpts={pts_n} | init={time.time()-t0:.1f}s",
    )
    return passed, cikarici


def test_5_harita_db():
    saha = Path("/home/gemstone/saha_test")
    fast_p = saha / "db_xfeat_k320_fast.npz"
    meta_p = saha / "meta.json"
    m640_p = saha / "mosaic_640.jpg"
    if not (fast_p.is_file() and meta_p.is_file() and m640_p.is_file()):
        return _sonuc_yaz(5, "Cevrimdisi Harita DB", False, "db_xfeat_k320_fast.npz / meta.json eksik"), None, None

    t0 = time.time()
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    z = np.load(fast_p, allow_pickle=False)
    lats, lons, scales, counts = z["lat"], z["lon"], z["scale_m"], z["counts"]
    pts_flat = z["pts"].astype(np.float32)
    des_flat = z["des"].astype(np.float32) * (1.0 / 127.0)
    db, off = [], 0
    for i in range(len(lats)):
        c = int(counts[i])
        db.append({
            "lat": float(lats[i]), "lon": float(lons[i]), "scale_m": float(scales[i]),
            "pts": pts_flat[off:off + c], "des": des_flat[off:off + c],
        })
        off += c
    sure = time.time() - t0
    ok = (len(db) >= 500) and (sure < 5.0)
    passed = _sonuc_yaz(
        5, "Cevrimdisi Harita DB", ok,
        f"{len(db)} karo | {sure:.2f} sn | Home=({meta['home_lat']:.5f}, {meta['home_lon']:.5f})",
    )
    return passed, meta, db


def test_6_konum_kilidi(cikarici, meta, db) -> bool:
    if cikarici is None or db is None:
        return _sonuc_yaz(6, "Uctan Uca Sanal GPS Kilidi", False, "NPU veya DB hazir degil")
    mosaic_p = Path("/home/gemstone/saha_test/mosaic.jpg")
    if not mosaic_p.is_file():
        return _sonuc_yaz(6, "Uctan Uca Sanal GPS Kilidi", False, "saha_test/mosaic.jpg yok")

    # Aktif haritanin merkezinden (Home) 100m'lik bolgeyi 45 deg dondurup hafif parlaklik degisimiyle kilitle
    mos = cv2.imread(str(mosaic_p))
    cx = int((meta["home_lon"] - meta["lon_w"]) / (meta["lon_e"] - meta["lon_w"]) * meta["w"])
    cy = int((meta["lat_n"] - meta["home_lat"]) / (meta["lat_n"] - meta["lat_s"]) * meta["h"])
    yarim = max(80, int(round(50.0 / meta["mpp"])))
    crop = mos[max(0, cy - yarim):cy + yarim, max(0, cx - yarim):cx + yarim]
    sq512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
    M0 = cv2.getRotationMatrix2D((256.0, 256.0), 45.0, 1.0)
    sorgu = cv2.warpAffine(sq512, M0, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    sorgu = np.clip(sorgu.astype(np.float32) * 0.92 + 6.0, 0, 255).astype(np.uint8)

    t0 = time.time()
    q_rotlar = []
    for aci in (0.0, 90.0, 180.0, 270.0, 315.0):
        M = cv2.getRotationMatrix2D((256.0, 256.0), aci, 1.0)
        rot = cv2.warpAffine(sorgu, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        rot256 = cv2.resize(rot, (256, 256), interpolation=cv2.INTER_AREA)
        qp, qd, _ = cikarici.cikar(rot256)
        q_rotlar.append((aci, qp, qd))

    adaylar = [c for c in db if haversine_m(meta["home_lat"], meta["home_lon"], c["lat"], c["lon"]) <= 200.0]
    esl = eslestir_ve_konumla(q_rotlar, adaylar, cos_esigi=0.76, ransac_top_k=5)
    sure_ms = (time.time() - t0) * 1000.0
    dist_m = float(haversine_m(meta["home_lat"], meta["home_lon"], esl["lat"], esl["lon"])) if esl["lat"] is not None else 9999.0
    ok = (esl["inlier"] >= 20) and (dist_m < 30.0)
    lat_s = f"{esl['lat']:.6f}, {esl['lon']:.6f}" if esl["lat"] is not None else "yok"
    return _sonuc_yaz(
        6, "Uctan Uca Sanal GPS Kilidi", ok,
        f"inlier={esl['inlier']} | sapma={dist_m:.1f}m | konum=({lat_s}) | {sure_ms:.0f} ms",
    )


def test_7_komutlar() -> bool:
    komutlar = ["/usr/local/bin/ucus-baslat", "/usr/local/bin/ucus-durdur", "/usr/local/bin/ucus-sonraki-acilista"]
    eksik = [k for k in komutlar if not os.access(k, os.X_OK)]
    kayit_dir = Path("/home/gemstone/ucus_kayitlari")
    kayit_dir.mkdir(parents=True, exist_ok=True)
    ok = (len(eksik) == 0) and os.access(str(kayit_dir), os.W_OK)
    detay = "ucus-baslat / ucus-durdur / ucus-sonraki-acilista hazir" if ok else f"Eksik: {eksik}"
    return _sonuc_yaz(7, "Ucus Komutlari ve Kayit", ok, detay)


def main() -> int:
    print("=" * 78)
    print("  SHS-VisNav — T3-GEM-O1 UCUS ONCESI YER TESTI")
    print("=" * 78)
    sonuclar = []
    sonuclar.append(test_1_sistem())
    sonuclar.append(test_2_kamera())
    sonuclar.append(test_3_imu())
    ok4, cikarici = test_4_npu()
    sonuclar.append(ok4)
    ok5, meta, db = test_5_harita_db()
    sonuclar.append(ok5)
    sonuclar.append(test_6_konum_kilidi(cikarici, meta, db))
    sonuclar.append(test_7_komutlar())

    gecen = sum(1 for x in sonuclar if x)
    print("=" * 78)
    if gecen == len(sonuclar):
        print(f"  SONUC: {gecen}/{len(sonuclar)} TEST GECTI — KART UCUSA HAZIR")
        print("=" * 78)
        return 0
    print(f"  SONUC: {gecen}/{len(sonuclar)} TEST GECTI — FAIL OLAN MADDEYI KONTROL EDIN")
    print("=" * 78)
    return 1


if __name__ == "__main__":
    sys.exit(main())
