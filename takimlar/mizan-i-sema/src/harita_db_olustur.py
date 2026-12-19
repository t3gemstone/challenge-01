"""Uydu haritasından konum veritabanı (.npz) üretir. Canlı demoda kartta, aynı (TIDL) modelle çalıştırılır.

Örnek (kartta, root ve /opt/t3-edgeai-env yüklüyken):
    python3 src/harita_db_olustur.py --model model --harita demo/harita.jpg --cikti demo/harita_db.npz
    # harita.json yanında olmalı: {"bounds": [sol_ust_enlem, sol_ust_boylam, sag_alt_enlem, sag_alt_boylam], "mpp": 0.8}
    # Karo merkezleri: --noktalar noktalar.csv (enlem,boylam) ya da harita üzerinde --adim-m aralıklı ızgara.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visloc import Gomucu, Harita, HaritaDB, noktalari_oku, onisleme_yukle, oturum_olustur  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Uydu haritasından VisLoc veritabanı üret")
    ap.add_argument("--model", required=True)
    ap.add_argument("--harita", required=True, help="kuzey-yukarı uydu görüntüsü (.jpg/.png); yanında aynı adlı .json")
    ap.add_argument("--meta", default=None, help="bounds/mpp json (varsayılan: harita ile aynı ad)")
    ap.add_argument("--noktalar", default=None, help="enlem,boylam CSV; yoksa ızgara kullanılır")
    ap.add_argument("--adim-m", type=float, default=None, help="ızgara aralığı (varsayılan preprocess.json grid_step_m)")
    ap.add_argument("--olcekler", default=None, help="virgüllü karo genişlikleri (m); varsayılan preprocess.json")
    ap.add_argument("--saglayici", default="otomatik", choices=["otomatik", "tidl", "cpu"])
    ap.add_argument("--cikti", required=True)
    args = ap.parse_args()

    cfg = onisleme_yukle(args.model)
    sess, sag = oturum_olustur(args.model, args.saglayici)
    gomucu = Gomucu(sess, cfg)
    harita = Harita.yukle(args.harita, args.meta)
    olcekler = [float(x) for x in args.olcekler.split(",")] if args.olcekler else cfg["gallery_scales_m"]
    if args.noktalar:
        lat, lon = noktalari_oku(args.noktalar)
    else:
        lat, lon = harita.izgara(args.adim_m or cfg["grid_step_m"], kenar_m=max(olcekler) / 2.0)
    print(f"[DB] {sag} | harita {harita.W}x{harita.H} px ({harita.w_m:.0f} x {harita.h_m:.0f} m) | "
          f"{len(lat)} nokta x {len(olcekler)} ölçek", flush=True)
    t0 = time.time()
    db = HaritaDB.olustur(gomucu, harita, lat, lon, olcekler)
    db.kaydet(args.cikti)
    print(f"[DB] {len(db)} karo -> {args.cikti} ({time.time() - t0:.1f} sn, sağlayıcı {sag})")


if __name__ == "__main__":
    main()
