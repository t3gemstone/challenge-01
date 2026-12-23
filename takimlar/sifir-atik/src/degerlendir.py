"""Juri degerlendirmesi: test-seti/ uzerinde macro-F1, dogruluk, FPS, gecikme -> sonuc.json

degerlendir.sh bu dosyayi cagirir. Elle denemek icin (repo kokunden):
  sudo python3 olcum/calistir.py --takim sifir-atik
ya da takim klasorunden:
  sudo su; source /opt/t3-edgeai-env
  python3 src/degerlendir.py --test-seti test-seti --sonuc /tmp/sonuc.json
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cekirdek import (VARSAYILAN_OMURGA, VARSAYILAN_SINIFLANDIRICI, Omurga,  # noqa: E402
                      Siniflandirici, goruntu_ac, json_yaz, ozellik_donustur, sinif_klasorlerini_tara,
                      siniflari_oku)

ISINMA = 5


def metrikler(y_gercek, y_tahmin, K):
    km = np.zeros((K, K), np.int64)
    for g, t in zip(y_gercek, y_tahmin):
        km[g, t] += 1
    f1 = []
    for c in range(K):
        tp = km[c, c]
        kes = tp / km[:, c].sum() if km[:, c].sum() else 0.0
        duy = tp / km[c, :].sum() if km[c, :].sum() else 0.0
        f1.append(float(2 * kes * duy / (kes + duy)) if (kes + duy) else 0.0)
    mevcut = [c for c in range(K) if km[c, :].sum() > 0]
    macro = float(np.mean([f1[c] for c in mevcut])) if mevcut else 0.0
    return macro, float(np.trace(km) / max(1, km.sum())), f1, km


def calistir(omurga, sf, yollar, mod):
    """Her goruntu icin: on isleme + omurga + siniflandirici sureleri (ms) ve tahminler.

    Dosyadan okuma/JPEG cozme olcume katilmaz; olculen sure, kameradan gelen bir kare icin
    canli uygulamada da harcanan suredir (on isleme + hizlandirici + siniflandirici).
    """
    tahminler, guvenler, uctan_uca, cikarim = [], [], [], []
    # isinma (ilk cagrilar TIDL'i yukler, olcume katilmaz)
    for yol in yollar[:ISINMA]:
        omurga.ham_cikti(omurga.tensore_cevir(goruntu_ac(yol), mod))
    for yol in yollar:
        g = goruntu_ac(yol)
        t0 = time.perf_counter()
        tensor = omurga.tensore_cevir(g, mod)
        t1 = time.perf_counter()
        cikti = omurga.ham_cikti(tensor)
        t2 = time.perf_counter()
        sinif, guven, _ = sf.tahmin(ozellik_donustur(cikti))
        t3 = time.perf_counter()
        tahminler.append(sinif)
        guvenler.append(guven)
        uctan_uca.append((t3 - t0) * 1000)
        cikarim.append((t2 - t1) * 1000)
    return tahminler, guvenler, np.array(uctan_uca), np.array(cikarim)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--test-seti", default=os.environ.get("TEST_SETI", "test-seti"))
    a.add_argument("--sonuc", default=None, help="sonuc.json yolu (varsayilan: $CIKTI_DIZINI/sonuc.json)")
    a.add_argument("--cikti", default=os.environ.get("CIKTI_DIZINI", "."), help="ek ciktilar (tahminler.csv vb.)")
    a.add_argument("--omurga", default=str(VARSAYILAN_OMURGA))
    a.add_argument("--siniflandirici", default=str(VARSAYILAN_SINIFLANDIRICI))
    a.add_argument("--cpu-karsilastirma", type=int, default=int(os.environ.get("CPU_KARSILASTIRMA", "100")),
                   help="Yalniz-CPU karsilastirmasinda kullanilacak goruntu sayisi (0 = kapali)")
    args = a.parse_args()
    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    sonuc_yolu = Path(args.sonuc) if args.sonuc else cikti / "sonuc.json"

    test = Path(args.test_seti)
    siniflar_test = siniflari_oku(test / "siniflar.txt")
    _, ornekler = sinif_klasorlerini_tara(test / "goruntuler", siniflar_test)
    if not ornekler:
        sys.exit(f"{test}/goruntuler altinda goruntu yok")

    sf = Siniflandirici(args.siniflandirici)
    bilinmeyen = sorted({c for _, c in ornekler} - set(sf.siniflar))
    if bilinmeyen:
        sys.exit(f"Test setinde siniflandiricinin bilmedigi siniflar var: {bilinmeyen}")
    K = len(sf.siniflar)
    y = [sf.siniflar.index(c) for _, c in ornekler]
    print(f"{len(ornekler)} test goruntusu, siniflar: {sf.siniflar}", flush=True)

    goruntuler = [yol for yol, _ in ornekler]

    omurga = Omurga(args.omurga, "tidl")
    mod = sf.on_isleme if sf.on_isleme in ("ham", "normalize") else omurga.on_isleme
    tahmin, guven, uu, ck = calistir(omurga, sf, goruntuler, mod)
    y_t = [sf.siniflar.index(t) for t in tahmin]
    macro, dogruluk, f1, km = metrikler(y, y_t, K)

    ek = {
        "dogruluk": round(dogruluk, 4),
        "tidl_aktif": 1.0 if omurga.tidl_aktif else 0.0,
        "cikarim_ort_ms": round(float(ck.mean()), 3),
        "cikarim_p95_ms": round(float(np.percentile(ck, 95)), 3),
    }
    for i, s in enumerate(sf.siniflar):
        if km[i, :].sum():
            ek[f"f1_{s}"] = round(f1[i], 4)

    # Yalniz CPU karsilastirmasi (hizlandirici kazanci)
    if args.cpu_karsilastirma > 0 and omurga.tidl_aktif:
        try:
            n = min(args.cpu_karsilastirma, len(goruntuler))
            secim = np.linspace(0, len(goruntuler) - 1, n).astype(int)
            cpu = Omurga(args.omurga, "cpu")
            t_cpu, _, uu_cpu, ck_cpu = calistir(cpu, sf, [goruntuler[i] for i in secim], mod)
            y_cpu = [sf.siniflar.index(t) for t in t_cpu]
            macro_cpu, dog_cpu, _, _ = metrikler([y[i] for i in secim], y_cpu, K)
            ek.update({
                "cpu_ornek_sayisi": float(n),
                "cpu_macro_f1": round(macro_cpu, 4),
                "cpu_dogruluk": round(dog_cpu, 4),
                "cpu_gecikme_ort_ms": round(float(uu_cpu.mean()), 3),
                "cpu_cikarim_ort_ms": round(float(ck_cpu.mean()), 3),
                "hizlanma_cikarim_kat": round(float(ck_cpu.mean() / max(ck.mean(), 1e-6)), 2),
                "hizlanma_uctan_uca_kat": round(float(uu_cpu.mean() / max(uu.mean(), 1e-6)), 2),
            })
        except Exception as hata:  # karsilastirma basarisiz olsa da ana sonuc yazilsin
            print(f"UYARI: CPU karsilastirmasi yapilamadi: {hata}", file=sys.stderr)

    sonuc = {
        "metrik_adi": "macro-F1",
        "metrik_degeri": round(macro, 4),
        "fps": round(1000.0 / float(uu.mean()), 2),
        "gecikme_ort_ms": round(float(uu.mean()), 3),
        "gecikme_p95_ms": round(float(np.percentile(uu, 95)), 3),
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": ek,
    }
    json_yaz(sonuc_yolu, sonuc)

    with open(cikti / "tahminler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "gercek", "tahmin", "guven", "uctan_uca_ms"])
        for (yol, gercek), t, g, s in zip(ornekler, tahmin, guven, uu):
            w.writerow([yol.name, gercek, t, f"{g:.4f}", f"{s:.2f}"])
    with open(cikti / "karisiklik_matrisi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gercek\\tahmin"] + sf.siniflar)
        for i, s in enumerate(sf.siniflar):
            w.writerow([s] + [int(v) for v in km[i]])

    print(f"macro-F1={macro:.4f}  dogruluk={dogruluk:.4f}  FPS={sonuc['fps']}  "
          f"gecikme={sonuc['gecikme_ort_ms']} ms  TIDL={'evet' if omurga.tidl_aktif else 'HAYIR'}")
    print(f"Sonuc: {sonuc_yolu}")


if __name__ == "__main__":
    main()
