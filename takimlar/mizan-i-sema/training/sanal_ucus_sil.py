#!/usr/bin/env python3
"""SHS-VisNav — Software-in-the-Loop (SIL) sanal ucus testi.

mosaic.jpg + meta.json uzerinde 60 sn'lik (2 Hz = 120 adim) kapali bir rota uretir,
her adimda asagi bakan sanal kamera karesini haritadan keser (yon + irtifa + goruntu
bozulmalari + pusula gurultusu, seed=42), kareyi visloc_xfeat.py boru hattindan
(XFeatCikarici -> eslestir_ve_konumla -> KalmanTakip2B) gecirir ve sonucu yazar:

  <cikti>/sil_demo.mp4        1280x640 yan yana (sol: kamera + HUD, sag: harita + izler)
  <cikti>/sil_telemetri.csv   t_s, gercek/tahmin konum, hata, inlier, kilit, heading
  <cikti>/db_cache_k<K>.npz   harita karo veritabani onbellegi (bir sonraki kosuda hizli)

PC'de CPUExecutionProvider, T3-GEM-O1 kartta (artifacts varsa) TIDLExecutionProvider
otomatik secilir. Yalnizca standart Python + numpy + cv2 + onnxruntime kullanir.

Ornek:
  python sanal_ucus_sil.py --saha C:/yol/dji_o1_stage --cikti C:/yol/sil_cikti
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")  # yerel PC'de isinmayi sinirla (numpy/ORT importundan once)

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BETIK_DIZINI = Path(__file__).resolve().parent
SRC_DIZINI = BETIK_DIZINI.parent / "src"
sys.path.insert(0, str(SRC_DIZINI))
from visloc_xfeat import (  # noqa: E402
    KalmanTakip2B,
    XFeatCikarici,
    eslestir_ve_konumla,
    haversine_m,
    xfeat_oturum_olustur,
)

M_PER_DEG_LAT = 111320.0


# ----------------------------------------------------------------------------- koordinat
class Harita:
    """mosaic.jpg piksel <-> lat/lon <-> yerel metre (home merkezli, dogu/kuzey)."""

    def __init__(self, saha: Path):
        self.meta = json.loads((saha / "meta.json").read_text(encoding="utf-8"))
        self.img = cv2.imread(str(saha / "mosaic.jpg"))
        if self.img is None:
            raise FileNotFoundError(f"mosaic.jpg okunamadi: {saha}")
        m = self.meta
        self.w, self.h, self.mpp = int(m["w"]), int(m["h"]), float(m["mpp"])
        self.cos_lat = math.cos(math.radians(m["home_lat"]))

    def latlon_to_px(self, lat, lon):
        m = self.meta
        px = (lon - m["lon_w"]) / (m["lon_e"] - m["lon_w"]) * self.w
        py = (m["lat_n"] - lat) / (m["lat_n"] - m["lat_s"]) * self.h
        return px, py

    def px_to_latlon(self, px, py):
        m = self.meta
        lon = m["lon_w"] + px / self.w * (m["lon_e"] - m["lon_w"])
        lat = m["lat_n"] - py / self.h * (m["lat_n"] - m["lat_s"])
        return lat, lon

    def en_to_latlon(self, e, n):
        m = self.meta
        return m["home_lat"] + n / M_PER_DEG_LAT, m["home_lon"] + e / (M_PER_DEG_LAT * self.cos_lat)


# ----------------------------------------------------------------------------- rota
def rota_uret(sure_s: float, hz: float, donus_r: float, rng: np.random.Generator, ilk_yon: float = 0.0):
    """Kapali rota (ilk_yon=0 icin): Home -> kuzey duz -> 90 sag -> dogu duz -> 180 sag (U) -> bati duz -> 90 sol -> eve.

    ilk_yon: tum rotayi bu acida dondurur (kalkis yonu, kuzeyden saat yonu derece).
    Doner: (e_m, n_m, heading_deg, irtifa_m) dizileri, adim sayisi = sure_s*hz.
    """
    r = donus_r
    # (tip, deger): ('duz', uzunluk_m) | ('yay', donus_acisi_deg; + sag, - sol)
    plan = [("duz", 200.0), ("yay", 90.0), ("duz", 200.0), ("yay", 180.0), ("duz", 200.0), ("yay", -90.0)]
    ds = 0.5  # m cozunurluk
    e, n, hdg = 0.0, 0.0, 0.0  # heading: kuzeyden saat yonu
    E, N, Hd = [e], [n], [hdg]
    for tip, deger in plan:
        if tip == "duz":
            for _ in range(int(deger / ds)):
                e += ds * math.sin(math.radians(hdg))
                n += ds * math.cos(math.radians(hdg))
                E.append(e); N.append(n); Hd.append(hdg)
        else:
            adim = int(abs(math.radians(deger)) * r / ds)
            dh = deger / adim
            for _ in range(adim):
                hdg += dh
                e += ds * math.sin(math.radians(hdg))
                n += ds * math.cos(math.radians(hdg))
                E.append(e); N.append(n); Hd.append(hdg)
    # son duz bacak: eve (guneye) kapat
    kalan = math.hypot(e, n)
    for _ in range(int(kalan / ds)):
        hdg_eve = math.degrees(math.atan2(-e, -n))
        e += ds * math.sin(math.radians(hdg_eve))
        n += ds * math.cos(math.radians(hdg_eve))
        E.append(e); N.append(n); Hd.append(hdg_eve % 360.0)
    E, N, Hd = np.array(E), np.array(N), np.array(Hd)
    # yerel (sag, ileri) -> dunya (dogu, kuzey): ileri=(sin y0, cos y0), sag=(cos y0, -sin y0)
    y0 = math.radians(ilk_yon)
    E, N = E * math.cos(y0) + N * math.sin(y0), -E * math.sin(y0) + N * math.cos(y0)
    Hd = (Hd + ilk_yon) % 360.0
    yol = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(E), np.diff(N)))])

    n_adim = int(round(sure_s * hz))
    t = np.arange(n_adim) / hz
    s = np.linspace(0.0, yol[-1], n_adim)
    e_t = np.interp(s, yol, E)
    n_t = np.interp(s, yol, N)
    hd_un = np.degrees(np.unwrap(np.radians(Hd)))
    hd_t = np.interp(s, yol, hd_un) % 360.0
    # irtifa 90-120 m arasi hafif dalgali (iki sinus + kucuk gurultu)
    alt = 105.0 + 10.0 * np.sin(2 * np.pi * t / 37.0) + 3.0 * np.sin(2 * np.pi * t / 11.0 + 1.0)
    alt = np.clip(alt + rng.normal(0.0, 0.8, n_adim), 90.0, 120.0)
    hiz = yol[-1] / sure_s
    return t, e_t, n_t, hd_t, alt, hiz, yol[-1]


# ----------------------------------------------------------------------------- sanal kamera
def sanal_kamera(harita: Harita, px: float, py: float, hdg_deg: float, alt_m: float,
                 hfov_deg: float, cikis_px: int, rng: np.random.Generator) -> np.ndarray:
    """Asagi bakan kamera: goruntunun ustu = ucus yonu. Kare kenari = 2*h*tan(hfov/2)."""
    ayak_m = 2.0 * alt_m * math.tan(math.radians(hfov_deg) / 2.0)
    s = (ayak_m / harita.mpp) / cikis_px  # cikis pikseli basina harita pikseli
    h = math.radians(hdg_deg)
    c = cikis_px / 2.0
    ch, sh = math.cos(h), math.sin(h)
    # cikis (u,v) -> harita (x,y): sag = (cos h, sin h), yukari(-v) = (sin h, -cos h)
    M = np.array([
        [s * ch, -s * sh, px - s * (ch * c - sh * c)],
        [s * sh, s * ch, py - s * (sh * c + ch * c)],
    ], dtype=np.float64)
    kare = cv2.warpAffine(harita.img, M, (cikis_px, cikis_px),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT101)

    # gercekcilik: parlaklik/kontrast, bulaniklik, sensor gurultusu
    alfa = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-18.0, 18.0)
    kare = kare.astype(np.float32) * alfa + beta
    sigma_b = rng.uniform(0.3, 1.3)
    kare = cv2.GaussianBlur(kare, (0, 0), sigma_b)
    kare += rng.normal(0.0, 4.0, kare.shape).astype(np.float32)
    return np.clip(kare, 0, 255).astype(np.uint8)


def kuzeye_dondur_256(kare: np.ndarray, hdg_deg: float) -> np.ndarray:
    """Kamera karesini olculen pusula acisiyla kuzey-yukari yap ve 256'ya indir."""
    hh, ww = kare.shape[:2]
    M = cv2.getRotationMatrix2D((ww / 2.0, hh / 2.0), -hdg_deg, 1.0)
    rot = cv2.warpAffine(kare, M, (ww, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    return cv2.resize(rot, (256, 256), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- harita DB
def harita_db(harita: Harita, cikarici: XFeatCikarici, onbellek: Path,
              merkez_px: tuple[float, float], yaricap_m: float,
              karolar_m=(72.0, 108.0), adim_orani: float = 0.55) -> list[dict]:
    """ucus_kaydedici.py ile ayni karo duzeni (72/108 m, %55 adim); rota cevresiyle sinirli."""
    if onbellek.is_file():
        z = np.load(onbellek, allow_pickle=False)
        db, off = [], 0
        for i, c in enumerate(z["counts"]):
            c = int(c)
            db.append({"lat": float(z["lat"][i]), "lon": float(z["lon"][i]), "scale_m": float(z["scale_m"][i]),
                       "pts": z["pts"][off:off + c], "des": z["des"][off:off + c]})
            off += c
        print(f"[DB] {len(db)} karo onbellekten yuklendi ({onbellek.name})", flush=True)
        return db

    t0 = time.time()
    r_px = yaricap_m / harita.mpp
    x_min, x_max = max(0, int(merkez_px[0] - r_px)), min(harita.w, int(merkez_px[0] + r_px))
    y_min, y_max = max(0, int(merkez_px[1] - r_px)), min(harita.h, int(merkez_px[1] + r_px))
    db = []
    for patch_m in karolar_m:
        p = int(round(patch_m / harita.mpp))
        st = int(round(p * adim_orani))
        for y in range(y_min, y_max - p, st):
            for x in range(x_min, x_max - p, st):
                crop256 = cv2.resize(harita.img[y:y + p, x:x + p], (256, 256), interpolation=cv2.INTER_AREA)
                pts, des, _ = cikarici.cikar(crop256)
                if len(pts) < 20:
                    continue
                lat, lon = harita.px_to_latlon(x + p / 2.0, y + p / 2.0)
                db.append({"lat": lat, "lon": lon, "scale_m": patch_m, "pts": pts, "des": des})
    print(f"[DB] {len(db)} karo {time.time() - t0:.1f} sn'de indekslendi.", flush=True)
    np.savez(onbellek,
             lat=np.array([c["lat"] for c in db]), lon=np.array([c["lon"] for c in db]),
             scale_m=np.array([c["scale_m"] for c in db]),
             counts=np.array([len(c["pts"]) for c in db], dtype=np.int32),
             pts=np.concatenate([c["pts"] for c in db]).astype(np.float32),
             des=np.concatenate([c["des"] for c in db]).astype(np.float32))
    return db


# ----------------------------------------------------------------------------- ana akis
def main():
    ap = argparse.ArgumentParser(description="SHS-VisNav SIL sanal ucus testi")
    ap.add_argument("--saha", required=True, help="mosaic.jpg + meta.json klasoru")
    ap.add_argument("--model", default=str(BETIK_DIZINI.parent / "model"), help="xfeat_tidl_256.onnx (+ artifacts_xfeat_int8)")
    ap.add_argument("--cikti", default="sil_cikti", help="cikti klasoru")
    ap.add_argument("--saglayici", default="otomatik", choices=["otomatik", "cpu", "tidl"])
    ap.add_argument("--sure", type=float, default=60.0, help="ucus suresi (sn)")
    ap.add_argument("--hz", type=float, default=2.0, help="isleme frekansi (Hz)")
    ap.add_argument("--ilk-yon", type=float, default=180.0,
                    help="kalkis yonu (derece). Samsun haritasinda 180: rota karada kalir (KD tarafi deniz)")
    ap.add_argument("--hfov", type=float, default=50.0, help="kamera yatay gorus acisi (derece)")
    ap.add_argument("--pusula-gurultu", type=float, default=5.0, help="pusula gurultu siniri (+-derece)")
    ap.add_argument("--top-k", type=int, default=320)
    ap.add_argument("--guven-esigi", type=int, default=20, help="kilit icin en az RANSAC inlier")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    harita = Harita(Path(args.saha))
    meta = harita.meta

    sess, saglayici = xfeat_oturum_olustur(args.model, args.saglayici)
    cikarici = XFeatCikarici(sess, top_k=args.top_k, nms_k=3, skor_esigi=0.04)
    print(f"[MODEL] Saglayici: {saglayici} | top_k={args.top_k} | OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']}", flush=True)

    # rota
    t_arr, e_arr, n_arr, hd_arr, alt_arr, hiz, uzunluk = rota_uret(args.sure, args.hz, 70.0, rng, args.ilk_yon)
    gercek = [harita.en_to_latlon(e, n) for e, n in zip(e_arr, n_arr)]
    gercek_px = np.array([harita.latlon_to_px(la, lo) for la, lo in gercek])
    print(f"[ROTA] {len(t_arr)} adim | {uzunluk:.0f} m | hiz {hiz:.1f} m/s | irtifa {alt_arr.min():.0f}-{alt_arr.max():.0f} m", flush=True)
    if (gercek_px.min() < 0) or (gercek_px[:, 0].max() >= harita.w) or (gercek_px[:, 1].max() >= harita.h):
        raise SystemExit("[ROTA] Rota harita disina tasiyor; daha buyuk mosaic kullanin.")

    # harita DB (rota cevresi + 250 m)
    merkez = gercek_px.mean(axis=0)
    yaricap = float(np.max(np.hypot(*(gercek_px - merkez).T))) * harita.mpp + 250.0
    db = harita_db(harita, cikarici, cikti / f"db_cache_k{args.top_k}.npz", tuple(merkez), yaricap)

    # sag panel: rota cevresini kare olarak kirp
    pay_px = 150.0 / harita.mpp
    x0 = max(0, int(gercek_px[:, 0].min() - pay_px)); x1 = min(harita.w, int(gercek_px[:, 0].max() + pay_px))
    y0 = max(0, int(gercek_px[:, 1].min() - pay_px)); y1 = min(harita.h, int(gercek_px[:, 1].max() + pay_px))
    kenar = max(x1 - x0, y1 - y0)
    x0 = int(min(max(0, (x0 + x1) / 2 - kenar / 2), harita.w - kenar)); y0 = int(min(max(0, (y0 + y1) / 2 - kenar / 2), harita.h - kenar))
    kenar = min(kenar, harita.w - x0, harita.h - y0)
    harita_panel = cv2.resize(harita.img[y0:y0 + kenar, x0:x0 + kenar], (640, 640), interpolation=cv2.INTER_AREA)
    olcek = 640.0 / kenar

    def panel_px(px, py):
        return int(round((px - x0) * olcek)), int(round((py - y0) * olcek))

    kf = KalmanTakip2B(meta["home_lat"], meta["home_lon"])
    dt = 1.0 / args.hz
    vid = cv2.VideoWriter(str(cikti / "sil_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.hz, (1280, 640))
    csv_f = open(cikti / "sil_telemetri.csv", "w", newline="", encoding="utf-8")
    yaz = csv.writer(csv_f)
    yaz.writerow(["t_s", "gercek_lat", "gercek_lon", "tahmin_lat", "tahmin_lon", "hata_m",
                  "inlier", "kilitli", "heading_gercek", "heading_olculen"])

    kayip = 0
    iz_gercek, iz_kf = [], []
    hatalar, kilitler = [], []
    t_bas = time.time()
    try:
        for i, t in enumerate(t_arr):
            g_lat, g_lon = gercek[i]
            gx, gy = gercek_px[i]
            hdg = float(hd_arr[i])
            hdg_olc = (hdg + float(np.clip(rng.normal(0.0, args.pusula_gurultu / 2.0),
                                           -args.pusula_gurultu, args.pusula_gurultu))) % 360.0

            kare = sanal_kamera(harita, gx, gy, hdg, float(alt_arr[i]), args.hfov, 512, rng)
            lat_p, lon_p = kf.tahmin(dt)

            qp, qd, npu_ms = cikarici.cikar(kuzeye_dondur_256(kare, hdg_olc))
            r_m = 95.0 if (kf.kilitli_basladi and kayip < 4) else 200.0
            adaylar = [c for c in db if haversine_m(lat_p, lon_p, c["lat"], c["lon"]) <= r_m] or db[:24]
            esl = eslestir_ve_konumla([(hdg_olc, qp, qd)], adaylar, cos_esigi=0.76, ransac_top_k=5)

            kilitli = esl["inlier"] >= args.guven_esigi and esl["lat"] is not None
            if kilitli:
                kayip = 0
                lat_k, lon_k = kf.guncelle(esl["lat"], esl["lon"], esl["inlier"])
            else:
                kayip += 1
                lat_k, lon_k = lat_p, lon_p
            hata = float(haversine_m(g_lat, g_lon, lat_k, lon_k))
            hatalar.append(hata); kilitler.append(kilitli)

            yaz.writerow([f"{t:.1f}", f"{g_lat:.7f}", f"{g_lon:.7f}", f"{lat_k:.7f}", f"{lon_k:.7f}",
                          f"{hata:.2f}", esl["inlier"], int(kilitli), f"{hdg:.1f}", f"{hdg_olc:.1f}"])

            # --- video karesi
            sol = cv2.resize(kare, (640, 640), interpolation=cv2.INTER_LINEAR)
            renk = (0, 230, 0) if kilitli else (0, 160, 255)
            cv2.rectangle(sol, (0, 0), (640, 92), (15, 15, 15), -1)
            cv2.putText(sol, f"SIL t={t:5.1f}s | {'KILITLI' if kilitli else 'KALMAN'} | inlier={esl['inlier']}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, renk, 2)
            cv2.putText(sol, f"Anlik hata: {hata:6.1f} m | irtifa {alt_arr[i]:5.1f} m",
                        (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1)
            cv2.putText(sol, f"Heading gercek {hdg:5.1f} | olculen {hdg_olc:5.1f} | {saglayici[:4]} {npu_ms:.0f}ms",
                        (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 220, 255), 1)
            cv2.arrowedLine(sol, (600, 150), (600, 112), (255, 255, 255), 2, tipLength=0.35)  # ucus yonu = yukari

            sag = harita_panel.copy()
            iz_gercek.append(panel_px(gx, gy))
            iz_kf.append(panel_px(*harita.latlon_to_px(lat_k, lon_k)))
            cv2.polylines(sag, [np.array([panel_px(x, y) for x, y in gercek_px], np.int32)], False, (120, 80, 40), 1)
            cv2.polylines(sag, [np.array(iz_gercek, np.int32)], False, (255, 120, 0), 2)   # mavi: gercek
            if len(iz_kf) >= 2:
                cv2.polylines(sag, [np.array(iz_kf, np.int32)], False, (0, 220, 60), 2)    # yesil: Kalman
            cv2.drawMarker(sag, panel_px(*harita.latlon_to_px(meta["home_lat"], meta["home_lon"])),
                           (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.circle(sag, iz_kf[-1], 9, (255, 255, 255), 2)
            cv2.circle(sag, iz_kf[-1], 7, (0, 0, 255), -1)                                 # kirmizi: anlik tahmin
            cv2.rectangle(sag, (0, 600), (640, 640), (15, 15, 15), -1)
            cv2.putText(sag, "mavi: gercek rota  yesil: Kalman tahmini  kirmizi: anlik konum",
                        (10, 626), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
            vid.write(np.hstack([sol, sag]))

            if i == 0 or (i + 1) % 20 == 0:
                print(f"  [{i + 1:3d}/{len(t_arr)} t={t:5.1f}s] kilit={int(kilitli)} inl={esl['inlier']:3d} hata={hata:6.1f} m", flush=True)
    finally:
        vid.release()
        csv_f.close()

    h = np.array(hatalar)
    k = np.array(kilitler, bool)
    print("\n================ SIL OZET ================")
    print(f"Saglayici            : {saglayici}")
    print(f"Adim / sure          : {len(h)} adim, {time.time() - t_bas:.1f} sn islem")
    print(f"Kilit orani          : %{100.0 * k.mean():.1f}")
    print(f"Kapili medyan hata   : {np.median(h[k]):.1f} m" if k.any() else "Kapili medyan hata   : - (kilit yok)")
    print(f"Genel medyan hata    : {np.median(h):.1f} m")
    print(f"P95 hata             : {np.percentile(h, 95):.1f} m")
    print(f"<50 m isabet orani   : %{100.0 * (h < 50.0).mean():.1f}")
    print(f"Cikti                : {cikti.resolve()}")


if __name__ == "__main__":
    main()
