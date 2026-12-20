#!/usr/bin/env python3
"""
test_kayitlari.txt'deki kayitlardan test-seti/ uretir.
  python3 training/test_seti_hazirla.py <kayit_klasoru>

test-seti/girdi/<kayit>.csv : yer.py'nin ham olcum kaydi (modelin gordugu tek sey)
test-seti/hedef/<kayit>.csv : her saniye icin dogru cevap
    zaman, parca, kotu_simdi (bu saniye kayip > %5), etiket (onumuzdeki 2 sn icinde kayip > %5)
"""
import csv, os, shutil, sys
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "src"))
from veri import kayit_isle


def main():
    klasor = sys.argv[1]
    with open(os.path.join(KOK, "training", "test_kayitlari.txt")) as f:
        adlar = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    for alt in ("girdi", "hedef"):
        d = os.path.join(KOK, "test-seti", alt)
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for ad in adlar:
        yol = os.path.join(klasor, ad + ".csv")
        r, neden = kayit_isle(yol)
        assert r is not None, (ad, neden)
        _, _, y, kotu, parca, zaman = r
        shutil.copy(yol, os.path.join(KOK, "test-seti", "girdi", ad + ".csv"))
        with open(os.path.join(KOK, "test-seti", "hedef", ad + ".csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["zaman", "parca", "kotu_simdi", "etiket"])
            for z, p, k, e in zip(zaman, parca, kotu, y):
                w.writerow([z, int(p), int(k), int(e)])
        print(f"{ad}: {len(y)} sn, {int(y.sum())} pozitif")


if __name__ == "__main__":
    main()
