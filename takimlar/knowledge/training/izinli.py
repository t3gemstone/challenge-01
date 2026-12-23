"""Yayın koşusu için yalnız elle onaylanan ve parmak izi değişmeyen kayıtları hazırlar."""
import argparse
import csv
import hashlib
import json
import wave
from collections import Counter
from pathlib import Path

import numpy as np

from kayitlar import KAYIT_DIZINI, OTURUM_DOSYASI, VERI, kayitlari_listele

KAYNAKLAR = {"itu_aris_ccby", "kielce_ccby", "ddl_surrey_ccby", "flip16_ccby", "kendi_kayit", "fsd50k", "dronenoise_ccby",
             "glasgow_ccby", "mavd_ccby", "freesound_ccby"}
ALANLAR = ["dosya", "kaynak", "kullanim", "sha256", "kanit", "onay"]


def fs_uygun(lisans):
    return lisans in {"CC0-1.0", "CC-BY-1.0", "CC-BY-2.0", "CC-BY-2.5", "CC-BY-3.0", "CC-BY-4.0"}


def ozet(yol):
    h = hashlib.sha256()
    with Path(yol).open("rb") as f:
        for blok in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blok)
    return h.hexdigest()


def adaylar():
    return {k.yol.relative_to(KAYIT_DIZINI).as_posix(): k for k in kayitlari_listele()
            if k.kullanim in ("egitim", "kalibrasyon") and k.kaynak in KAYNAKLAR}


def listele(yol):
    aday = adaylar()
    if not aday:
        raise SystemExit(f"Uygun kayıt yok: {KAYIT_DIZINI}")
    with yol.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(ALANLAR)
        for ad, k in aday.items():
            w.writerow([ad, k.kaynak, k.kullanim, ozet(k.yol), "", ""])
    print(f"{len(aday)} aday. İncelediğiniz satırlara kanıt ve evet yazın: {yol}")


def hazirla(liste, hedef):
    aday = adaylar()
    with liste.open(encoding="utf-8-sig", newline="") as f:
        secim = [r for r in csv.DictReader(f) if r["onay"].strip().lower() == "evet"]
    if not secim:
        raise SystemExit("Onaylı kayıt yok")
    hedef.mkdir(parents=True, exist_ok=False)
    satirlar, gorulen, say = [], set(), Counter()
    with (hedef / "ses.pcm").open("xb") as out:
        for r in secim:
            ad = r["dosya"]
            k = aday.get(ad)
            if (not k or not r["kanit"].strip() or k.kaynak != r["kaynak"]
                    or k.kullanim != r["kullanim"] or ozet(k.yol) != r["sha256"]):
                raise SystemExit(f"Kaynak, atama, kanıt veya özet geçersiz: {ad}")
            with wave.open(str(k.yol), "rb") as w:
                if w.getparams()[:3] != (1, 2, 16000):
                    raise SystemExit(f"Mono 16 bit 16 kHz gerekli: {ad}")
                n = w.getnframes() // 8000
                ham = w.readframes(n * 8000)
            if not n or len(ham) != n * 16000:
                raise SystemExit(f"Kısa veya eksik kayıt: {ad}")
            kimlik = hashlib.sha256(ham).hexdigest()
            if kimlik in gorulen:
                raise SystemExit(f"Tekrarlanan ses: {ad}")
            gorulen.add(kimlik)
            # İsteğe bağlı `haric_parcalar` sütunu: çıkarılacak 10 s'lik parça numaraları (ör. "0;3;4").
            # Yalnız eğitim kayıtlarında kullanılır; kalibrasyon kesitleri bitişik kalmalı.
            haric = {int(p) for p in (r.get("haric_parcalar") or "").replace(",", ";").split(";") if p.strip()}
            if haric:
                if k.kullanim != "egitim":
                    raise SystemExit(f"Parça çıkarma yalnız eğitim kayıtlarında: {ad}")
                pencereler = np.frombuffer(ham, "<i2").reshape(n, 8000)
                kalan = [i for i in range(n) if i // 20 not in haric]
                if not kalan:
                    raise SystemExit(f"Bütün parçalar çıkarılmış, kaydı onaylamayın: {ad}")
                ham, n = pencereler[kalan].tobytes(), len(kalan)
            out.write(ham)
            say[k.kullanim, k.pozitif] += n
            satirlar.append(dict(r, sinif=k.sinif, pencere=n))
    if len(say) != 4:
        raise SystemExit("Eğitim ve kalibrasyonda iki sınıf da bulunmalı")
    belge = dict(kayitlar=satirlar, pcm=ozet(hedef / "ses.pcm"), atamalar=ozet(OTURUM_DOSYASI))
    (hedef / "kaynak.json").write_text(json.dumps(belge, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Pencere adetleri (kullanım, drone):", dict(say))


def yukle(hedef):
    belge_yolu = Path(hedef) / "kaynak.json"
    belge = json.loads(belge_yolu.read_text(encoding="utf-8"))
    pcm = belge_yolu.with_name("ses.pcm")
    if ozet(pcm) != belge["pcm"] or ozet(OTURUM_DOSYASI) != belge["atamalar"]:
        raise SystemExit("Ses veya oturum listesi değişti. Yeni paket hazırlayın.")
    satir = belge["kayitlar"]
    if any(r["kaynak"] not in KAYNAKLAR or r["kullanim"] not in ("egitim", "kalibrasyon")
           or not r["kanit"].strip() or r["onay"].strip().lower() != "evet" for r in satir):
        raise SystemExit("Uygun olmayan kaynak")
    from kayitlar import oturumlari_oku
    import re
    atamalar = oturumlari_oku()
    for r in satir:
        sinif = r["sinif"]
        yol = Path(r["dosya"])
        oturum = re.sub(r"_\d{8}_\d{6}$", "", yol.stem.removeprefix(sinif + "_"))
        atama = atamalar.get((sinif, oturum), {})
        if (yol.parent.as_posix() != sinif or r["kullanim"] != atama.get("kullanim")
                or r["kaynak"] != atama.get("kaynak")):
            raise SystemExit("Kayıt ataması geçersiz")
    idx = np.repeat(np.arange(len(satir)), [r["pencere"] for r in satir])
    x = np.memmap(pcm, dtype="<i2", mode="r", shape=(len(idx), 8000))
    kal = np.array([r["kullanim"] == "kalibrasyon" for r in satir])[idx]
    poz = np.array([r["sinif"] == "drone" for r in satir])[idx]
    kaynak = np.array([r["kaynak"] for r in satir])[idx]
    return x, kal, poz, kaynak, idx, ozet(belge_yolu)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    grup = ap.add_mutually_exclusive_group(required=True)
    grup.add_argument("--listele", type=Path)
    grup.add_argument("--hazirla", type=Path)
    ap.add_argument("--hedef", type=Path, default=VERI / "izinli")
    a = ap.parse_args()
    if a.listele:
        listele(a.listele)
    else:
        hazirla(a.hazirla, a.hedef)
