"""Omurganin ne kadarinin TIDL hizlandiricisinda calistigini raporlar (README icin).

  sudo su; source /opt/t3-edgeai-env
  python3 src/hizlandirici_raporu.py

TI artefakt klasorundeki alt grafik (subgraph) dosyalarini ve allowedNode.txt'yi okur,
ONNX modelindeki toplam dugum sayisiyla karsilastirir. Ayrica TIDL ve yalniz-CPU cikarim surelerini olcer.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cekirdek import VARSAYILAN_OMURGA, Omurga, OmurgaAyarlari  # noqa: E402


def onnx_dugum_sayisi(yol: Path):
    try:
        import onnx  # type: ignore

        model = onnx.load(str(yol))
        return len(model.graph.node), sorted({n.op_type for n in model.graph.node})
    except Exception:
        return None, None


def main():
    ayar = OmurgaAyarlari(Path(sys.argv[1]) if len(sys.argv) > 1 else VARSAYILAN_OMURGA)
    print(f"Model: {ayar.onnx.name}")
    print(f"Artefakt klasoru: {ayar.artefakt}")
    alt_graflar = sorted(ayar.artefakt.glob("*_tidl_net.bin")) if ayar.artefakt.is_dir() else []
    print(f"TIDL alt grafik sayisi: {len(alt_graflar)}  {[p.name for p in alt_graflar]}")
    izinli = ayar.artefakt / "allowedNode.txt"
    if izinli.is_file():
        satirlar = [s.strip() for s in izinli.read_text(errors="replace").splitlines() if s.strip()]
        try:
            adet = int(satirlar[0])
            print(f"Hizlandiriciya atanan dugum sayisi (allowedNode.txt): {adet}")
        except (ValueError, IndexError):
            print(f"allowedNode.txt: {len(satirlar)} satir")
    toplam, tipler = onnx_dugum_sayisi(ayar.onnx)
    if toplam:
        print(f"ONNX modelindeki toplam dugum: {toplam}; islem turleri: {', '.join(tipler)}")
    print("Yorum: tek alt grafik + izinli dugum sayisi ~ toplam dugum ise omurganin tamami C7x/MMA'da calisir.")

    girdi = None
    for saglayici in ("tidl", "cpu"):
        try:
            o = Omurga(ayar.dizin, saglayici)
        except Exception as hata:
            print(f"{saglayici}: acilamadi ({hata})")
            continue
        if girdi is None:
            from PIL import Image

            girdi = o.tensore_cevir(Image.new("RGB", (640, 360), (120, 130, 140)))
        for _ in range(5):
            o.ham_cikti(girdi)
        sureler = []
        for _ in range(50):
            t0 = time.perf_counter()
            o.ham_cikti(girdi)
            sureler.append((time.perf_counter() - t0) * 1000)
        etiket = "TIDL" if o.tidl_aktif else "CPU"
        print(f"{saglayici} istendi -> {etiket}: ort {np.mean(sureler):.2f} ms, p95 {np.percentile(sureler, 95):.2f} ms")


if __name__ == "__main__":
    main()
