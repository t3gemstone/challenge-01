"""Canlı / video VisLoc: kameradan (ya da video, görüntü klasöründen) gelen her karede konum tahmini.

PC'de ve kartta çalışır. Görüntü alma ve ekran için OpenCV kullanılır (kartta GStreamer destekli cv2 gerekir).

Örnekler:
    # PC: görüntü klasörü + hazır veritabanı, gerçek konum CSV'siyle hata ölçümü
    python src/canli.py --model model --db harita_db.npz --kaynak ornekler/ --gercek etiketler.csv
    # Kart: IMX219 (CSI) GStreamer hattı, ekransız, sonuçları kaydet
    python3 src/canli.py --model model --db demo/harita_db.npz --ekransiz --kayit demo/cikti.mp4 \
        --kaynak "v4l2src device=/dev/video-imx219-cam0 ! video/x-bayer,width=1920,height=1080 ! ... ! appsink"

Klavye (ekran açıkken): SPACE duraklat, G yerel/küresel arama, R izi sıfırla, Q/ESC çıkış.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visloc import Gomucu, Harita, HaritaDB, haversine_m, onisleme_yukle, oturum_olustur  # noqa: E402


class Kaynak:
    """Video dosyası, kamera numarası, GStreamer hattı ya da görüntü klasörü."""

    def __init__(self, kaynak: str):
        import cv2
        self.cv2, self.cap, self.dosyalar, self.i = cv2, None, [], 0
        p = Path(kaynak)
        if p.is_dir():
            self.dosyalar = sorted(f for f in p.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        elif kaynak.isdigit():
            self.cap = cv2.VideoCapture(int(kaynak))
        elif "!" in kaynak:
            self.cap = cv2.VideoCapture(kaynak, cv2.CAP_GSTREAMER)
        else:
            self.cap = cv2.VideoCapture(str(p))
        if self.cap is not None and not self.cap.isOpened():
            raise RuntimeError(f"Kaynak açılamadı: {kaynak}")

    def oku(self):
        """(ok, BGR kare, ad)"""
        if self.cap is not None:
            ok, kare = self.cap.read()
            self.i += 1
            return ok, kare, f"kare_{self.i:06d}"
        if self.i >= len(self.dosyalar):
            return False, None, ""
        f = self.dosyalar[self.i]
        self.i += 1
        return True, self.cv2.imread(str(f)), f.name

    def kapat(self):
        if self.cap is not None:
            self.cap.release()


def gercek_oku(yol: str):
    """dosya_adi/enlem/boylam (test-seti) ya da video_frame_idx/lat/lon (fpv_senkron) CSV -> {anahtar: (lat, lon)}"""
    d = {}
    with open(yol, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if "dosya_adi" in r:
                d[r["dosya_adi"]] = (float(r["enlem"]), float(r["boylam"]))
            elif "video_frame_idx" in r:
                d[f"kare_{int(r['video_frame_idx']) + 1:06d}"] = (float(r["lat"]), float(r["lon"]))
    return d


def harita_paneli(cv2, boyut, db: HaritaDB, iz, gercek_iz, harita: Harita | None):
    if harita is not None:
        tuval = cv2.cvtColor(np.asarray(harita.img.resize((boyut, boyut))), cv2.COLOR_RGB2BGR)
        ust, alt, sol, sag = harita.lt_lat, harita.rb_lat, harita.lt_lon, harita.rb_lon
    else:
        tuval = np.full((boyut, boyut, 3), 24, np.uint8)
        pl, pb = (db.lat.max() - db.lat.min()) * 0.08 + 1e-5, (db.lon.max() - db.lon.min()) * 0.08 + 1e-5
        ust, alt, sol, sag = db.lat.max() + pl, db.lat.min() - pl, db.lon.min() - pb, db.lon.max() + pb

    def px(la, lo):
        x = int(round((lo - sol) / (sag - sol) * (boyut - 1)))
        y = int(round((ust - la) / (ust - alt) * (boyut - 1)))
        return min(max(x, 0), boyut - 1), min(max(y, 0), boyut - 1)

    if harita is None:
        for la, lo in zip(db.lat[:: max(1, len(db) // 2000)], db.lon[:: max(1, len(db) // 2000)]):
            cv2.circle(tuval, px(la, lo), 1, (70, 75, 85), -1)
    for noktalar, renk in ((gercek_iz, (60, 220, 60)), (iz, (0, 200, 255))):
        if len(noktalar) >= 2:
            cv2.polylines(tuval, [np.array([px(a, b) for a, b in noktalar], np.int32)], False, renk, 2, cv2.LINE_AA)
    if iz:
        cv2.circle(tuval, px(*iz[-1]), 9, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(tuval, "Turuncu: tahmin  Yesil: gercek", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
    return tuval


def main():
    ap = argparse.ArgumentParser(description="Canlı VisLoc konum tahmini")
    ap.add_argument("--model", required=True)
    ap.add_argument("--kaynak", required=True, help="video, kamera no, GStreamer hattı ya da görüntü klasörü")
    ap.add_argument("--db", default=None, help="hazır harita_db.npz")
    ap.add_argument("--harita", default=None, help="uydu haritası (.jpg + .json); --db yoksa veritabanı buradan üretilir")
    ap.add_argument("--saglayici", default="otomatik", choices=["otomatik", "tidl", "cpu"])
    ap.add_argument("--atla", type=int, default=1, help="her N karede bir işle")
    ap.add_argument("--yaricap-m", type=float, default=400.0, help="yerel takip arama yarıçapı (0 = hep küresel)")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--gercek", default=None, help="gerçek konum CSV'si (hata ölçümü ve yeşil iz için)")
    ap.add_argument("--ekransiz", action="store_true")
    ap.add_argument("--kayit", default=None, help="yan yana çıktı videosu (.mp4)")
    ap.add_argument("--log", default=None, help="kare bazlı tahmin CSV'si")
    args = ap.parse_args()

    import cv2

    cfg = onisleme_yukle(args.model)
    sess, sag = oturum_olustur(args.model, args.saglayici)
    gomucu = Gomucu(sess, cfg)
    harita = Harita.yukle(args.harita) if args.harita else None
    if args.db and Path(args.db).exists():
        db = HaritaDB.yukle(args.db)
    elif harita is not None:
        lat, lon = harita.izgara(cfg["grid_step_m"], kenar_m=max(cfg["gallery_scales_m"]) / 2.0)
        db = HaritaDB.olustur(gomucu, harita, lat, lon, cfg["gallery_scales_m"])
        if args.db:
            db.kaydet(args.db)
    else:
        raise SystemExit("--db ya da --harita gerekli")
    gercek = gercek_oku(args.gercek) if args.gercek else {}
    print(f"[HAZIR] {sag} | {len(db)} karo | yerel yarıçap {args.yaricap_m} m", flush=True)

    kaynak = Kaynak(args.kaynak)
    P = 512
    yazici = cv2.VideoWriter(args.kayit, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (2 * P, P)) if args.kayit else None
    log = open(args.log, "w", newline="", encoding="utf-8") if args.log else None
    logw = csv.writer(log) if log else None
    if logw:
        logw.writerow(["kare", "tahmin_enlem", "tahmin_boylam", "benzerlik", "mod", "gecikme_ms", "hata_m"])

    iz, gercek_iz, hatalar, son, duraklat, n = [], [], [], None, False, 0
    yerel = args.yaricap_m > 0
    while True:
        if not duraklat:
            ok, kare, ad = kaynak.oku()
            if not ok:
                break
            n += 1
            if n % max(args.atla, 1):
                continue
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            q = gomucu.sorgu(rgb, tta=True)
            s = db.ara(q, top_k=args.top_k, son_konum=son if yerel else None, yaricap_m=args.yaricap_m if yerel else None)
            ms = (time.perf_counter() - t0) * 1000.0
            son = (s["lat"], s["lon"])
            iz = (iz + [son])[-400:]
            hata = None
            if ad in gercek:
                g = gercek[ad]
                gercek_iz = (gercek_iz + [g])[-400:]
                hata = float(haversine_m(g[0], g[1], son[0], son[1]))
                hatalar.append(hata)
            if logw:
                logw.writerow([ad, f"{son[0]:.7f}", f"{son[1]:.7f}", f"{s['benzerlik']:.4f}", s["mod"], f"{ms:.1f}",
                               "" if hata is None else f"{hata:.1f}"])

            sol = cv2.resize(kare, (P, P))
            cv2.rectangle(sol, (0, 0), (P, 92), (15, 18, 24), -1)
            cv2.putText(sol, f"Tahmin: {son[0]:.6f}, {son[1]:.6f}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 120), 2)
            satir = f"Benzerlik {s['benzerlik']:.2f} | {s['mod']} | {ms:.0f} ms | {sag.replace('ExecutionProvider', '')}"
            cv2.putText(sol, satir, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
            if hata is not None:
                cv2.putText(sol, f"Hata: {hata:.0f} m | medyan {np.median(hatalar):.0f} m", (10, 78),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
            birlesik = np.hstack([sol, harita_paneli(cv2, P, db, iz, gercek_iz, harita)])
            if yazici:
                yazici.write(birlesik)
            if not args.ekransiz:
                cv2.imshow("VisLoc - T3 Gemstone", birlesik)
            if args.ekransiz and n % 25 == 0:
                print(f"{ad}: {son[0]:.6f},{son[1]:.6f} {ms:.0f} ms" + ("" if hata is None else f" hata {hata:.0f} m"), flush=True)
        if not args.ekransiz:
            k = cv2.waitKey(1 if not duraklat else 50) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                duraklat = not duraklat
            elif k == ord("g"):
                yerel = not yerel
            elif k == ord("r"):
                iz, gercek_iz, son = [], [], None

    kaynak.kapat()
    if yazici:
        yazici.release()
    if log:
        log.close()
    if hatalar:
        h = np.array(hatalar)
        print(f"[ÖZET] {len(h)} kare | medyan {np.median(h):.1f} m | %<50 m {np.mean(h <= 50) * 100:.1f} | "
              f"%<100 m {np.mean(h <= 100) * 100:.1f}")
    if not args.ekransiz:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
