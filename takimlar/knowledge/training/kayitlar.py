"""Kendi mikrofon kayıtlarımızı oturum ataması (oturumlar.csv) ile birlikte listeler.

Kayıtlar: VERI_DIZINI/kayitlar/<sinif>/<sinif>_<oturum>_<YYYYmmdd>_<HHMMSS>.wav (training/kaydet.py)
Her kaydın kullanımı (test / kalibrasyon / egitim / haric) training/oturumlar.csv'deki (sinif, oturum)
satırından gelir. CSV'de olmayan kayıt "atanmamış" sayılır ve hiçbir yerde kullanılmaz; böylece bir
kaydın yanlışlıkla hem test setine hem eğitime girmesi kodla engellenir.

Yalnızca standart kütüphane + numpy (A bilgisayarında ve kartta da çalışır).
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path

KLASOR = Path(__file__).resolve().parent
REPO_KOKU = KLASOR.parents[2]
VERI = Path(os.environ.get("VERI_DIZINI", REPO_KOKU.parent / "data"))
KAYIT_DIZINI = VERI / "kayitlar"
OTURUM_DOSYASI = Path(os.environ.get("OTURUM_DOSYASI", KLASOR / "oturumlar.csv"))
POZITIF = "drone"
KULLANIMLAR = ("test", "kalibrasyon", "egitim", "haric")
_ZAMAN = re.compile(r"_(\d{8})_(\d{6})$")


@dataclass
class Kayit:
    yol: Path
    sinif: str
    oturum: str
    kullanim: str | None  # None: oturumlar.csv'de yok
    mesafe_m: str = ""
    ortam: str = ""
    kaynak: str = ""

    @property
    def pozitif(self) -> bool:
        return self.sinif == POZITIF


def oturumlari_oku(yol: Path = OTURUM_DOSYASI) -> dict[tuple[str, str], dict]:
    satirlar = [s for s in yol.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]
    sonuc = {}
    for i, s in enumerate(csv.DictReader(satirlar), start=2):
        anahtar = (s["sinif"].strip(), s["oturum"].strip())
        kullanim = s["kullanim"].strip()
        if kullanim not in KULLANIMLAR:
            raise SystemExit(f"{yol}: '{kullanim}' geçersiz kullanım ({anahtar}); seçenekler: {KULLANIMLAR}")
        if anahtar in sonuc:
            raise SystemExit(f"{yol}: {anahtar} iki kez yazılmış")
        sonuc[anahtar] = {k: (v or "").strip() for k, v in s.items()}
    return sonuc


def kayitlari_listele(kok: Path = KAYIT_DIZINI, uyar: bool = True) -> list[Kayit]:
    oturumlar = oturumlari_oku()
    kayitlar, atanmamis = [], set()
    for yol in sorted(kok.glob("*/*.wav")):
        sinif = yol.parent.name
        govde = yol.stem
        if not govde.startswith(sinif + "_"):
            continue
        oturum = _ZAMAN.sub("", govde[len(sinif) + 1:])
        bilgi = oturumlar.get((sinif, oturum))
        if bilgi is None:
            atanmamis.add((sinif, oturum))
        kayitlar.append(Kayit(yol, sinif, oturum, bilgi["kullanim"] if bilgi else None,
                              bilgi.get("mesafe_m", "") if bilgi else "", bilgi.get("ortam", "") if bilgi else "",
                              bilgi.get("kaynak", "") if bilgi else ""))
    if uyar and atanmamis:
        print(f"UYARI: oturumlar.csv'de olmayan {len(atanmamis)} oturum KULLANILMAYACAK: "
              + ", ".join(f"{s}/{o}" for s, o in sorted(atanmamis)[:10]))
    return kayitlar


def ozet(kayitlar: list[Kayit]) -> str:
    """Kullanım x sınıf tablosu (dakika)."""
    import wave
    tablo: dict[str, dict[str, float]] = {}
    for k in kayitlar:
        with wave.open(str(k.yol)) as w:
            dk = w.getnframes() / w.getframerate() / 60
        tablo.setdefault(k.sinif, {}).setdefault(k.kullanim or "atanmamis", 0.0)
        tablo[k.sinif][k.kullanim or "atanmamis"] += dk
    sutunlar = [*KULLANIMLAR, "atanmamis"]
    satirlar = [f"{'sinif':<12}" + "".join(f"{s:>12}" for s in sutunlar)]
    for sinif, d in sorted(tablo.items()):
        satirlar.append(f"{sinif:<12}" + "".join(f"{d.get(s, 0):>11.1f}m" for s in sutunlar))
    return "\n".join(satirlar)


if __name__ == "__main__":
    ks = kayitlari_listele()
    print(f"{len(ks)} kayıt, {KAYIT_DIZINI}")
    if ks:
        print(ozet(ks))
