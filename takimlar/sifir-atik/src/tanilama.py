"""On isleme dogru mu? Omurganin ImageNet tahminlerine bakarak kontrol eder.

Kameraya bir KUPA / SISE / MUZ gosterip fotograf cekin (src/kamera.py --kaydet kupa.jpg), sonra:
  sudo su; source /opt/t3-edgeai-env
  python3 src/tanilama.py --goruntu kupa.jpg

Iki on isleme modu (ham / normalize) icin ilk 5 ImageNet sinifini yazar. Nesneyi anlamli taniyan
mod dogrudur. Kodun otomatik sectigi modla ayni degilse:
  python3 training/ozellik_cikar.py --on-isleme <dogru_mod>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cekirdek import VARSAYILAN_OMURGA, Omurga, goruntu_ac  # noqa: E402

# Sik kullanilan bazi ImageNet sinif numaralari (0 tabanli, 1000 sinif)
IMAGENET = {
    440: "beer bottle (bira sisesi)", 473: "can opener", 478: "carton (karton kutu)", 487: "cellular telephone",
    504: "coffee mug (kupa)", 508: "computer keyboard", 549: "envelope (zarf)", 673: "mouse (fare)",
    700: "paper towel", 728: "plastic bag (poset)", 737: "pop bottle (pet sise)", 898: "water bottle (su sisesi)",
    907: "wine bottle", 948: "Granny Smith (elma)", 950: "orange (portakal)", 954: "banana (muz)",
    968: "cup (fincan)", 999: "toilet tissue",
}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--goruntu", required=True, nargs="+")
    a.add_argument("--omurga", default=str(VARSAYILAN_OMURGA))
    a.add_argument("--saglayici", choices=["tidl", "cpu"], default="tidl")
    args = a.parse_args()

    o = Omurga(args.omurga, args.saglayici)
    print(f"Girdi: {o.girdi_adi} {o.girdi_tipi} {o.girdi_sekli} | otomatik secilen mod: {o.on_isleme} | "
          f"{'TIDL' if o.tidl_aktif else 'CPU'}")
    modlar = ["ham"] if "uint8" in o.girdi_tipi else ["ham", "normalize"]
    for yol in args.goruntu:
        g = goruntu_ac(yol)
        print(f"\n== {yol}")
        for mod in modlar:
            cikti = o.ham_cikti(o.tensore_cevir(g, mod))
            kaydir = 1 if cikti.size == 1001 else 0  # 1001 sinifli modellerde 0 = arka plan
            x = cikti - cikti.max()
            p = np.exp(x) / np.exp(x).sum()
            ilk5 = np.argsort(-cikti)[:5]
            metin = ", ".join(f"{i - kaydir}:{IMAGENET.get(int(i - kaydir), '?')} %{p[i] * 100:.0f}" for i in ilk5)
            print(f"  {mod:9s} -> {metin}")
    print("\nIpuclari: '?' olan numaralari internette 'imagenet class <numara>' diye arayabilirsiniz.")


if __name__ == "__main__":
    main()
