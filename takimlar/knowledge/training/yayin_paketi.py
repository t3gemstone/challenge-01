"""Dinleme listesindeki kabul edilen klipleri yeni bir pakete alır. Girdileri değiştirmez."""
import argparse
import csv
import hashlib
import re
import shutil
from pathlib import Path

import numpy as np

from izinli import fs_uygun, ozet
from kayitlar import VERI, oturumlari_oku
from paket_kontrol import denetle


def oku(yol):
    with yol.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def yaz(yol, satirlar):
    with yol.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)


def fs_indeks(sinif):
    # acik_veri_hazirla.Yazici, indirilen PCM16 kaydını bu dönüşümle yeniden yazar.
    from cikarim import wav_oku
    kok = VERI / "freesound" / sinif
    sonuc = {}
    for r in oku(kok / "liste.csv"):
        if r["durum"] != "tamam" or not r["id"].isdigit():
            continue
        yol = kok / (r["id"] + ".wav")
        if not yol.exists():
            continue
        pcm = np.clip(np.round(wav_oku(yol) * 32767), -32768, 32767).astype("<i2")
        sonuc.setdefault(hashlib.sha256(pcm).digest(), []).append(r)
    return sonuc


def yayinla(aday, inceleme, hedef):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cikarim import wav_oku

    if hedef.exists():
        raise SystemExit("Yeni, boş bir hedef yolu seçin")
    bilgi = oku(aday / "bilgi.csv")
    satirlar = oku(inceleme)
    karar = {r["dosya"]: r for r in satirlar}
    if (len(karar) != len(satirlar) or len(karar) != len(bilgi)
            or set(karar) != {b["dosya"] for b in bilgi}):
        raise SystemExit("İnceleme ve bilgi listeleri uyuşmuyor")
    secilen, atif, indeks = [], [], {}
    for b in bilgi:
        ad = b["dosya"]
        r = karar[ad]
        if r["karar"] == "ret":
            continue
        if r["karar"] != "kabul" or r["dinlendi"] != "evet" or not r["kanit"].strip():
            raise SystemExit(f"Eksik dinleme kararı veya kanıt: {ad}")
        yol = aday / "ornekler" / ad
        if (not yol.resolve().is_relative_to((aday / "ornekler").resolve())
                or ad != f"{b['sinif']}/{yol.name}" or b["sinif"] not in ("drone", "drone_yok")
                or ozet(yol) != r["sha256"] or b["kaynak"] != r["kaynak"]
                or b["alt_tur"] != r["alt_tur"]):
            raise SystemExit(f"Klip veya kimlik değişmiş: {ad}")
        if b["kaynak"] == "freesound":
            alt = b["alt_tur"]
            if not re.fullmatch("[a-z0-9_-]+", alt):
                raise SystemExit("Geçersiz alt tür")
            if alt not in indeks:
                indeks[alt] = fs_indeks(alt)
            kayit = VERI / "kayitlar" / alt / r["kayit"]
            if Path(r["kayit"]).name != r["kayit"]:
                raise SystemExit("Geçersiz kayıt adı")
            x = wav_oku(kayit)
            bas = round(float(r["baslangic_sn"]) * 16000)
            kesit = np.clip(np.round(x[bas:bas + 160000] * 32767), -32768, 32767).astype("<i2")
            if bas < 0 or not np.array_equal(kesit, wav_oku(yol) * 32768):
                raise SystemExit(f"Kaynak kesiti uyuşmuyor: {ad}")
            es = indeks[alt].get(hashlib.sha256((x * 32768).astype("<i2")).digest(), [])
            if len(es) != 1 or not fs_uygun(es[0]["lisans"]) or not es[0]["yazar"].strip() or not es[0]["adres"]:
                raise SystemExit(f"Tekil ve izinli Freesound kaydı bulunamadı: {ad}")
            fs = es[0]
            surum = fs["lisans"].split("-")[-1]
            tur = "publicdomain/zero" if fs["lisans"].startswith("CC0") else "licenses/by"
            atif.append(dict(dosya=ad, id=fs["id"], yazar=fs["yazar"], adres=fs["adres"],
                             lisans=fs["lisans"], lisans_url=f"https://creativecommons.org/{tur}/{surum}/",
                             baslangic_sn=r["baslangic_sn"], islem="16 kHz mono PCM16, 10 s kesit"))
        secilen.append(b)
    if {r["sinif"] for r in secilen} != {"drone", "drone_yok"}:
        raise SystemExit("İki sınıfta da kabul edilmiş örnek gerekli")
    paket = hedef / "test-seti"
    hedef.mkdir(parents=True)
    for b in secilen:
        yol = Path("ornekler") / b["dosya"]
        (paket / yol.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(aday / yol, paket / yol)
    shutil.copyfile(aday / "siniflar.txt", paket / "siniflar.txt")
    yaz(paket / "bilgi.csv", secilen)
    if atif:
        (hedef / "docs").mkdir()
        yaz(hedef / "docs/freesound_atif.csv", atif)
    sorunlar = denetle(paket, oturumlari_oku())
    if sorunlar:
        raise SystemExit("\n".join(sorunlar))
    print(f"Kontrol geçti. Kabul {len(secilen)}, ret {len(bilgi)-len(secilen)}, Freesound {len(atif)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("aday", type=Path)
    ap.add_argument("inceleme", type=Path)
    ap.add_argument("hedef", type=Path)
    a = ap.parse_args()
    yayinla(a.aday, a.inceleme, a.hedef)
