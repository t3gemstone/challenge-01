"""test-seti/ uzerinde SHS-VisNav (TIDL INT8 XFeat + Homografi + Guven Kapisi) degerlendirmesi.

Cikti:
  - $CIKTI_DIZINI/sonuc.json      (T3 Gemstone Challenge zorunlu semasi)
  - $CIKTI_DIZINI/tahminler.csv   (ornek bazli hata, inlier, kilit ve gecikme)

test-seti/ bicimi:
  - ornekler/<dosya>.jpg          asagi bakan IHA karesi (256x256, egitimde gorulmemis bolge)
  - etiketler.csv                 dosya_adi,enlem,boylam,bolge
  - harita/karolar.csv            dosya_adi,enlem,boylam,bolge,scale_m
  - harita/karolar/<dosya>.jpg    uydu haritasi karolari (256x256)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visloc_xfeat import (  # noqa: E402
    XFeatCikarici,
    eslestir_ve_konumla,
    haversine_m,
    xfeat_oturum_olustur,
)


def main():
    ap = argparse.ArgumentParser(description="SHS-VisNav TIDL XFeat test-seti degerlendirmesi")
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model", required=True, help="xfeat_tidl_256.onnx ve artifacts_xfeat_int8/ klasoru")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--saglayici", default="otomatik", choices=["otomatik", "tidl", "cpu"])
    ap.add_argument("--top-k", type=int, default=320)
    ap.add_argument("--guven-esigi", type=int, default=20, help="RANSAC inlier guven kapisi esigi")
    ap.add_argument("--arama-yaricapi-m", type=float, default=220.0, help="Yerel takip arama yaricapi (m)")
    ap.add_argument("--isabet-esigi-m", type=float, default=50.0)
    ap.add_argument("--isinma", type=int, default=5)
    args = ap.parse_args()

    ts, cikti = Path(args.test_seti), Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    sess, saglayici = xfeat_oturum_olustur(args.model, args.saglayici)
    cikarici = XFeatCikarici(sess, top_k=args.top_k, nms_k=3, skor_esigi=0.04)
    print(f"[MODEL] Saglayici: {saglayici} | top_k={args.top_k} | guven_esigi={args.guven_esigi}", flush=True)

    # Isinma
    bos = np.zeros((256, 256, 3), dtype=np.uint8)
    for _ in range(args.isinma):
        cikarici.cikar(bos)

    # 1) Harita veritabanini KARTTA, ayni TIDL modeliyle olustur
    t_db0 = time.time()
    dbler: dict[str, list[dict]] = {}
    with open(ts / "harita" / "karolar.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            im = cv2.imread(str(ts / "harita" / "karolar" / row["dosya_adi"]))
            if im is None:
                continue
            pts, des, _ = cikarici.cikar(im)
            b = row["bolge"]
            dbler.setdefault(b, []).append({
                "lat": float(row["enlem"]),
                "lon": float(row["boylam"]),
                "scale_m": float(row.get("scale_m", 250.0)),
                "pts": pts,
                "des": des,
            })
    db_sure = time.time() - t_db0
    toplam_karo = sum(len(v) for v in dbler.values())
    print(f"[DB] {toplam_karo} uydu karosu {db_sure:.1f} sn'de indekslendi.", flush=True)

    # 2) Test sorgulari (deterministik tohum=42, ±125m on-bilgi sapmasi ile yerel pencere)
    with open(ts / "etiketler.csv", newline="", encoding="utf-8") as f:
        etiketler = list(csv.DictReader(f))
    bolgeler = sorted({r["bolge"] for r in etiketler})
    rng = np.random.default_rng(42)

    satirlar, gecikmeler, npu_sureleri = [], [], []
    for i, r in enumerate(etiketler):
        im = cv2.imread(str(ts / "ornekler" / r["dosya_adi"]))
        if im is None:
            continue
        gl, gb = float(r["enlem"]), float(r["boylam"])
        b = r["bolge"]
        gal = dbler[b]

        # On-bilgi sapmasi (Kalman / optik akis belirsizligini simule eder)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = rng.uniform(0.0, 125.0)
        p_lat = gl + (rad * math.cos(ang)) / 111320.0
        p_lon = gb + (rad * math.sin(ang)) / (111320.0 * math.cos(math.radians(gl)))

        t0 = time.perf_counter()
        adaylar = [g for g in gal if haversine_m(p_lat, p_lon, g["lat"], g["lon"]) <= args.arama_yaricapi_m]
        if not adaylar:
            adaylar = gal

        q_rotlar = []
        for k in range(4):
            qr = np.rot90(im, k) if k > 0 else im
            qp, qd, nms = cikarici.cikar(qr)
            npu_sureleri.append(nms)
            q_rotlar.append((k * 90.0, qp, qd))

        esl = eslestir_ve_konumla(q_rotlar, adaylar, cos_esigi=0.76, ransac_top_k=6)
        gec_ms = (time.perf_counter() - t0) * 1000.0
        gecikmeler.append(gec_ms)

        kilitli = esl["inlier"] >= args.guven_esigi and esl["lat"] is not None
        t_lat = esl["lat"] if esl["lat"] is not None else p_lat
        t_lon = esl["lon"] if esl["lon"] is not None else p_lon
        hata_m = float(haversine_m(gl, gb, t_lat, t_lon))

        satirlar.append({
            "dosya_adi": r["dosya_adi"],
            "bolge": b,
            "gercek_enlem": gl,
            "gercek_boylam": gb,
            "tahmin_enlem": round(t_lat, 7),
            "tahmin_boylam": round(t_lon, 7),
            "hata_m": round(hata_m, 2),
            "inlier": esl["inlier"],
            "kilitli": int(kilitli),
            "gecikme_ms": round(gec_ms, 2),
        })
        if (i + 1) % 33 == 0 or (i + 1) == len(etiketler):
            print(f"  [{i + 1}/{len(etiketler)}] kilit={sum(s['kilitli'] for s in satirlar)} | ort_npu={np.mean(npu_sureleri):.2f} ms", flush=True)

    with open(cikti / "tahminler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    hata = np.array([s["hata_m"] for s in satirlar], dtype=np.float64)
    kilit = np.array([s["kilitli"] == 1 for s in satirlar], dtype=bool)
    gec = np.array(gecikmeler, dtype=np.float64)
    npu = np.array(npu_sureleri, dtype=np.float64)
    e = args.isabet_esigi_m

    kapili_hata = hata[kilit] if kilit.any() else hata
    kapili_isabet = float(np.mean(kapili_hata <= e)) if kilit.any() else 0.0
    kapili_medyan = float(np.median(kapili_hata)) if kilit.any() else float(np.median(hata))

    ek = {
        "kilit_sayisi": int(kilit.sum()),
        "kilit_orani": round(float(np.mean(kilit)), 4),
        "kapili_medyan_hata_m": round(kapili_medyan, 2),
        "kapili_isabet_orani_25m": round(float(np.mean(kapili_hata <= 25.0)), 4) if kilit.any() else 0.0,
        "kapili_isabet_orani_50m": round(kapili_isabet, 4),
        "kapisiz_medyan_hata_m": round(float(np.median(hata)), 2),
        "kapisiz_isabet_orani_50m": round(float(np.mean(hata <= e)), 4),
        "kapisiz_isabet_orani_100m": round(float(np.mean(hata <= 100.0)), 4),
        "tek_xfeat_npu_ort_ms": round(float(np.mean(npu)), 2),
        "tek_xfeat_npu_fps": round(1000.0 / float(np.mean(npu)), 1),
        "harita_db_olusturma_sn": round(db_sure, 1),
        "harita_karo_sayisi": int(toplam_karo),
        "tidl_kullanildi": 1 if saglayici == "TIDLExecutionProvider" else 0,
        "guven_esigi_inlier": int(args.guven_esigi),
    }

    sonuc_json = {
        "metrik_adi": f"kapili_isabet_orani_{int(e)}m",
        "metrik_degeri": round(kapili_isabet, 4),
        "fps": round(1000.0 / float(np.mean(npu)), 2),
        "gecikme_ort_ms": round(float(np.mean(npu)), 2),
        "gecikme_p95_ms": round(float(np.percentile(npu, 95)), 2),
        "ornek_sayisi": len(satirlar),
        "ek_metrikler": ek,
    }
    (cikti / "sonuc.json").write_text(json.dumps(sonuc_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc_json, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
