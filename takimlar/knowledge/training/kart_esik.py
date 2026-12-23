"""Doğrulanmış kalibrasyon kliplerinde kart çıktısıyla eşik taraması. Test klibi kabul etmez."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cikarim import DroneModeli, klip_alarmi, pencereler, wav_oku
from kayitlar import oturumlari_oku


TOLERANS = 0.02  # kaynak ortalaması yakalamada en iyiye bu kadar yakın ayarlar "eşdeğer" sayılır.
# 17 Ara 08.00, yeni model görülmeden: 4 s daha erken uyarı, 2 puanlık yakalama farkından değerli kabul edildi.
ESIKLER = [x / 100 for x in range(30, 96, 5)] + [0.97, 0.98, 0.99]


def tara(veri, tolerans=TOLERANS):
    """Seçim kuralı (17 Ara, gecikme düzeltmesi):
    1. Yanlış alarm hem toplamda hem kaynak ortalamasında en çok %1 olmalı.
    2. Bu ayarlar içinde en yüksek kaynak ortalaması yakalama B bulunur.
    3. Yakalaması B - tolerans'tan düşük olmayanlar içinden en KISA ortalama süresi seçilir
       (alarm gecikmesi ortalama süresine bağlıdır); eşitlikte yakalama yüksek, yanlış alarm düşük olan.
    tolerans=0 eski kuralı verir (en yüksek yakalama, eşitlikte kısa süre)."""
    p = np.array([r["p"] for r in veri])
    y = np.array([r["sinif"] == "drone" for r in veri])
    kaynak = np.array([r["kaynak"] for r in veri])
    if not y.any() or y.all() or not np.isfinite(p).all():
        raise ValueError("İki sınıf ve geçerli tahminler gerekli")
    sonuclar = []
    for sn in range(1, 6):
        for esik in ESIKLER:
            kararlar = [klip_alarmi(d, esik, sn) for d in p]
            karar = np.array([k[0] for k in kararlar])
            ilk = [k[1] for k, poz in zip(kararlar, y) if poz and k[0]]
            tp, fp = int(sum(karar & y)), int(sum(karar & ~y))
            fn, tn = int(sum(~karar & y)), int(sum(~karar & ~y))
            def oran(maske):
                return float(np.mean([karar[maske & (kaynak == k)].mean() for k in np.unique(kaynak[maske])]))
            sonuclar.append(dict(sn=sn, esik=esik, tp=tp, fp=fp, fn=fn, tn=tn,
                                  f1=2 * tp / (2 * tp + fp + fn), far=fp / (fp + tn),
                                  kaynak_yakalama=oran(y), kaynak_far=oran(~y),
                                  ilk_alarm_ortanca=float(np.median(ilk)) if ilk else None))
    uygun = [s for s in sonuclar if s["tp"] > 0 and max(s["far"], s["kaynak_far"]) <= 0.01]
    if not uygun:
        return None, sonuclar
    en_iyi = max(s["kaynak_yakalama"] for s in uygun)
    yakin = [s for s in uygun if s["kaynak_yakalama"] >= en_iyi - tolerans - 1e-12]
    return min(yakin, key=lambda s: (s["sn"], -s["kaynak_yakalama"], s["far"])), sonuclar


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("klasor", type=Path)
    ap.add_argument("cikti", type=Path)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.cikti.exists():
        ap.error("Yeni bir sonuç adı seçin")
    atama = oturumlari_oku()
    with (a.klasor / "kalibrasyon.csv").open(encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    yollar = []
    gorulen = set()
    for r in satirlar:
        bilgi = atama.get((r["alt_tur"], r["oturum"]), {})
        yol = (a.klasor / "ornekler" / r["dosya"]).resolve()
        if (bilgi.get("kullanim") != "kalibrasyon" or bilgi.get("kaynak") != r["kaynak"]
                or not yol.is_relative_to((a.klasor / "ornekler").resolve())
                or r["sinif"] != ("drone" if r["alt_tur"] == "drone" else "drone_yok")
                or r["sha256"] in gorulen or hashlib.sha256(yol.read_bytes()).hexdigest() != r["sha256"]):
            ap.error(f"Kalibrasyon ataması, dosya veya tekrar hatası: {yol.name}")
        yollar.append(yol)
        gorulen.add(r["sha256"])
    if not yollar:
        ap.error("Boş liste")
    model = DroneModeli(cpu=a.cpu)
    for r, yol in zip(satirlar, yollar):
        x = wav_oku(yol)
        if len(x) != 160000:
            ap.error("10 saniyelik klip gerekli")
        r["p"] = [model.olasilik(p) for p in pencereler(x)]
    sec, tum = tara(satirlar)
    rapor = dict(model=hashlib.sha256(model.model_yolu.read_bytes()).hexdigest(),
                 arka_uc=model.arka_uc, secilen=sec, tarama=tum, klipler=satirlar)
    with a.cikti.open("x", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False)
    print(model.arka_uc, len(satirlar), sec)


if __name__ == "__main__":
    main()
