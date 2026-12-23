"""Egitim goruntulerinden omurga ozelliklerini (TIDL hizlandiricisinda) cikarir.

Kartta root olarak calistirin:
  sudo su
  source /opt/t3-edgeai-env
  python3 training/ozellik_cikar.py --veri veri/egitim

Cikti: training/ozellikler.npz  (X: ozellikler, y: sinif no, siniflar, kaynak dosya adlari)
Veri artirma: her goruntunun yatay aynasi ve hafif parlaklik degisimi de eklenir.
On isleme modu (ham/normalize) burada bir kez secilir (model bilgisinden) ve siniflandiriciya yazilir; boylece
egitim, degerlendirme ve canli uygulama birebir ayni on islemeyi kullanir.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import ImageEnhance, ImageOps

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))
from cekirdek import (VARSAYILAN_OMURGA, Omurga, goruntu_ac, ozellik_donustur,  # noqa: E402
                      sinif_klasorlerini_tara, siniflari_oku)


def on_isleme_belirle(omurga: Omurga, istenen: str) -> str:
    """On isleme modunu model bilgisinden secer.

    - Model uint8 girdi bekliyorsa: ham (normalizasyon modelin icindedir).
    - Float girdi + param.yaml'da input_optimization: true -> ham, aksi halde normalize (ImageNet).
    Emin olmak icin: python3 src/tanilama.py --goruntu <bir kupa fotografi>.jpg
    (dogru modda ImageNet ilk 5 tahmini 'coffee mug/cup' gibi anlamli cikar). Gerekirse --on-isleme ile zorlayin.
    """
    if istenen in ("ham", "normalize") and "uint8" not in omurga.girdi_tipi:
        print(f"On isleme elle secildi: {istenen}")
        return istenen
    print(f"On isleme: {omurga.on_isleme}  (girdi tipi {omurga.girdi_tipi}, "
          f"input_optimization={omurga.ayar.girdi_optimizasyonu})")
    return omurga.on_isleme


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--veri", default=str(KOK / "veri" / "egitim"), help="<veri>/<sinif>/*.jpg")
    a.add_argument("--siniflar", default=str(KOK / "test-seti" / "siniflar.txt"),
                   help="Sinif sirasi icin siniflar.txt (yoksa klasor adlari alfabetik)")
    a.add_argument("--omurga", default=str(VARSAYILAN_OMURGA))
    a.add_argument("--cikti", default=str(KOK / "training" / "ozellikler.npz"))
    a.add_argument("--saglayici", choices=["tidl", "cpu"], default="tidl")
    a.add_argument("--on-isleme", choices=["auto", "ham", "normalize"], default="auto")
    a.add_argument("--artirma-yok", action="store_true", help="Veri artirmayi kapat")
    args = a.parse_args()

    siniflar = siniflari_oku(Path(args.siniflar)) if Path(args.siniflar).is_file() else None
    siniflar, ornekler = sinif_klasorlerini_tara(Path(args.veri), siniflar)
    if not ornekler:
        sys.exit(f"{args.veri} altinda goruntu yok. Once src/veri_topla.py ile veri toplayin.")
    sayim = {s: sum(1 for _, c in ornekler if c == s) for s in siniflar}
    print("Siniflar ve goruntu sayilari:", sayim)
    eksik = [s for s, n in sayim.items() if n == 0]
    if eksik:
        print(f"UYARI: su siniflarda egitim goruntusu yok: {eksik}")

    omurga = Omurga(args.omurga, args.saglayici)
    mod = on_isleme_belirle(omurga, args.on_isleme)

    X, y, kaynak, grup = [], [], [], []
    t0 = time.time()
    for i, (yol, sinif) in enumerate(ornekler):
        g = goruntu_ac(yol)
        varyantlar = [g]
        if not args.artirma_yok:
            varyantlar += [ImageOps.mirror(g), ImageEnhance.Brightness(g).enhance(0.8 + 0.4 * ((i % 5) / 4))]
        for v in varyantlar:
            X.append(ozellik_donustur(omurga.ham_cikti(omurga.tensore_cevir(v, mod))))
            y.append(siniflar.index(sinif))
            kaynak.append(yol.name)
            grup.append(i)  # ayni fotograftan uretilen ornekler ayni grupta (dogrulama sizintisi olmasin)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(ornekler)} goruntu islendi")
    sure = time.time() - t0
    X = np.stack(X).astype(np.float32)
    Path(args.cikti).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.cikti, X=X, y=np.array(y, np.int64), grup=np.array(grup, np.int64),
        siniflar=np.array(siniflar), kaynak=np.array(kaynak), on_isleme=np.array(mod),
        omurga_adi=np.array(Path(args.omurga).resolve().name),
        saglayici=np.array("TIDL" if omurga.tidl_aktif else "CPU"),
    )
    print(f"Tamam: {X.shape[0]} ornek x {X.shape[1]} ozellik -> {args.cikti}  "
          f"({sure:.1f} sn, omurga: {'TIDL' if omurga.tidl_aktif else 'CPU'})")


if __name__ == "__main__":
    main()
