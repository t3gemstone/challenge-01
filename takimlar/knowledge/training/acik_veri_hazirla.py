"""Açık (lisansı uygun) dış veri setlerini kendi kayıt düzenimize aktarır: kendi mikrofon kaydımız yerine geçer.

Neden: Yalnızca DADS ile eğitilen model başka mikrofon/ortamda kaydedilmiş drone sesinde çöküyor (15 Ara,
training/dis_test.py: ITU %1, Svanström %53 klip yakalama). Çözüm, farklı mikrofon, saha ve drone modellerinden
veri; değerlendirme de EĞİTİMDE HİÇ GÖRÜLMEMİŞ saha/kaynaklarda.

Çıktı (kayitlar.py düzeni, bütün hat değişmeden çalışır):
  VERI_DIZINI/kayitlar/<sinif>/<sinif>_<oturum>_<YYYYmmdd>_<HHMMSS>.wav   16 kHz, mono, 16 bit
  training/oturumlar.csv'ye oturum satırları (zaten olanlar tekrar yazılmaz)
Böylece test_seti_olustur.py (test), esik_analizi.py (kalibrasyon), hazirla.py --yalniz-kayitlar + egit.py (egitim)
aynen kullanılır.

Kaynaklar ve kullanım (kaynak/saha düzeyinde ayrık; aynı kayıt iki kullanıma girmez):
  ITU ARIS Lab. Acoustic Drone Dataset (CC BY 4.0, Muhaciroglu & Akgul 2026, doi 10.5281/zenodo.22682339)
      Tek oturum, dış ortam, birkaç m - ~2 km. Yayıncının aralık-ayrık bölümü (split_interval_disjoint.json):
      train -> egitim, val -> kalibrasyon, test -> test.  Sınıflar: drone, ortam (aynı kayıttaki arka plan)
      Not: bazı parçalarda araştırma grubunun (yayına onay vermiş) konuşması duyulabiliyor.
  Svanström drone detection dataset (CC0, doi 10.5281/zenodo.5500576)
      İsveç, dış ortam, 90 x 10 s. Tamamı -> test.  Sınıflar: drone, helikopter, ortam
  Kielce UAV dataset (CC BY 4.0, Mięsikowska 2023, doi 10.5281/zenodo.15190811)
      17 drone, 4 saha (Polonya), 1,7 m yükseklikte kayıt cihazı; drone 5-10 m yükseklikte, 0-8 m yatay uzaklıkta
      asılı. Ses OLYMPUSLS11/*.WAV (44,1 kHz). Adında '_sekwencja' geçenler operatörün sesli komut dizileri:
      KONUŞMA içerdiği için ALINMAZ. Kalanlar (drone başına 45 x ~70 s) yalnızca drone.
      Saha düzeyinde: Kielce + Gdańsk + Dębogórze D7-D11 -> egitim, Dębogórze D12-D13 -> kalibrasyon,
      Łapalice D14-D17 -> test (3'ü eğitimde olmayan altı pervaneli model).

  DDL, Surrey (CC BY 4.0, Safavi vd. 2022, doi 10.5281/zenodo.6459183): training/ddl_indir.py ile seçilmiş
      10 s bloklar. İngiltere, dış ortam, 8 kanallı dizinin tek kanalı, DJI Mini 2 + Phantom 4 Pro, ~30 m irtifa,
      1-249 m yatay menzil. Yalnızca drone. Oturum (uçuş) düzeyinde: <=100 m'lik uçuşlar -> egitim; birer uçuş
      her drone/menzil bandından -> kalibrasyon; 100/150/199/248 m ve 31 Mart'ın son uçuşları -> test
      (mesafe eğrisi için).

  16 kanallı DJI Flip seti (CC BY 4.0, Wang vd. 2026, doi 10.5281/zenodo.23613504): training/flip_indir.py ile
      kayıt başına tek kanal. Çin, yerden dinleme, DJI Flip asılı 5-70 m yatay / 5-30 m yükseklik, sessiz ve kentsel
      dış ortam. Drone: GÜN (yayın grubu) düzeyinde ayrım; sessiz 25.04/27.04/13.05 + kentsel 25.05/01.07 -> egitim,
      sessiz 17.05 -> kalibrasyon, sessiz 22.05 + kentsel 02.07 (30-50 m) -> test.
      Drone yok: saha arka planları (kavşak -> egitim, kampüs kapısı trafiği -> kalibrasyon, göbek kavşak + ağaçta
      rüzgâr -> test, adsız 12 arka plan 6/3/3) ve hoparlörden yeniden kayıtlar (FSD50K CC0; matkap, motor, fan,
      otobüs -> egitim; uçak, motosiklet, böcek, siren -> test). Kalabalık (insan sesi) alınmaz.

  Freesound dış ortam sesleri (training/freesound_indir.py helikopter ucak cim_bicme motosiklet bocek trafik)
      --freesound SINIF:KULLANIM (ör. helikopter:test). Yalnızca CC0 / CC-BY klipler. Test için: eğitimdeki Freesound
      sınıflarının (fon, fan, supurge, klima) yazarları ve ESC-50'nin kaynak kayıtları (DADS'ta da var) çıkarılır.

Kullanım:
  python training/acik_veri_hazirla.py --itu <...>/itu-aris-lab-acoustic-drone-dataset \\
      --svan <...>/Data/Audio --kielce <...>/kielce            # kielce: X4_D1_MATRICE300/NORSONIC140/... klasörleri
  python training/acik_veri_hazirla.py ... --kuru             # yalnızca ne yapılacağını yaz
"""
from __future__ import annotations

from izinli import fs_uygun
import argparse
import csv
import json
import re
import sys
import wave
from collections import defaultdict
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kayitlar import KAYIT_DIZINI, OTURUM_DOSYASI, oturumlari_oku  # noqa: E402

SR = 16000

KIELCE_SAHA = {**{d: "kielce" for d in (1, 2)}, **{d: "gdansk" for d in (3, 4, 5, 6)},
               **{d: "debogorze" for d in range(7, 14)}, **{d: "lapalice" for d in range(14, 18)}}
KIELCE_TARIH = {"kielce": "20230315", "gdansk": "20230415", "debogorze": "20230416", "lapalice": "20230418"}


def kielce_kullanim(d: int) -> str:
    if KIELCE_SAHA[d] == "lapalice":
        return "test"
    if d in (12, 13):
        return "kalibrasyon"
    return "egitim"


def oku(yol: Path) -> np.ndarray:
    sr, x = wavfile.read(str(yol))
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128) / 128
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return yeniden_ornekle(x, sr)


def yeniden_ornekle(x: np.ndarray, sr: int) -> np.ndarray:
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


class Yazici:
    def __init__(self, kuru: bool):
        self.kuru = kuru
        self.satirlar: dict[tuple[str, str], dict] = {}
        self.sure = defaultdict(float)
        self.sayi = 0

    def yaz(self, x: np.ndarray, sinif: str, oturum: str, tarih: str, saniye: int, kullanim: str,
            mesafe_m="", ortam="dis", kaynak="", aciklama=""):
        assert re.fullmatch(r"[a-z0-9-]+", oturum), oturum
        anahtar = (sinif, oturum)
        satir = {"sinif": sinif, "oturum": oturum, "kullanim": kullanim, "mesafe_m": str(mesafe_m),
                 "ortam": ortam, "kaynak": kaynak, "aciklama": aciklama}
        if anahtar in self.satirlar and self.satirlar[anahtar]["kullanim"] != kullanim:
            raise SystemExit(f"{anahtar} iki farklı kullanıma atanıyor")
        self.satirlar[anahtar] = satir
        self.sure[(kaynak, kullanim, sinif)] += len(x) / SR
        self.sayi += 1
        if self.kuru:
            return
        saat = f"{saniye // 3600 % 24:02d}{saniye // 60 % 60:02d}{saniye % 60:02d}"
        yol = KAYIT_DIZINI / sinif / f"{sinif}_{oturum}_{tarih}_{saat}.wav"
        while yol.exists():  # aynı saniye: bir sonraki saniye
            saniye += 1
            saat = f"{saniye // 3600 % 24:02d}{saniye // 60 % 60:02d}{saniye % 60:02d}"
            yol = KAYIT_DIZINI / sinif / f"{sinif}_{oturum}_{tarih}_{saat}.wav"
        yol.parent.mkdir(parents=True, exist_ok=True)
        tepe = float(np.abs(x).max()) if len(x) else 0.0
        if tepe > 1.0:
            x = x / tepe
        with wave.open(str(yol), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16).tobytes())

    def csv_guncelle(self):
        mevcut = oturumlari_oku()
        yeni = [s for k, s in sorted(self.satirlar.items()) if k not in mevcut]
        cakisan = [k for k, s in self.satirlar.items() if k in mevcut and mevcut[k]["kullanim"] != s["kullanim"]]
        if cakisan:
            print(f"UYARI: oturumlar.csv'de farklı kullanımla zaten var (dokunulmadı): {cakisan[:5]}")
        if self.kuru or not yeni:
            print(f"oturumlar.csv: {len(yeni)} yeni satır" + (" (kuru çalışma, yazılmadı)" if self.kuru else ""))
            return
        alanlar = ["sinif", "oturum", "kullanim", "mesafe_m", "ortam", "kaynak", "aciklama"]
        metin = OTURUM_DOSYASI.read_text(encoding="utf-8")
        if not metin.endswith("\n"):
            metin += "\n"
        from io import StringIO
        tampon = StringIO()
        w = csv.DictWriter(tampon, fieldnames=alanlar, lineterminator="\n")
        for s in yeni:
            w.writerow(s)
        OTURUM_DOSYASI.write_text(metin + tampon.getvalue(), encoding="utf-8")
        print(f"oturumlar.csv: {len(yeni)} yeni satır yazıldı")


# ---------------------------------------------------------------------------------------------- kaynaklar
def itu(kok: Path, y: Yazici):
    g = json.loads((kok / "groups.json").read_text(encoding="utf-8"))
    atama = json.loads((kok / "splits" / "split_interval_disjoint.json").read_text(encoding="utf-8"))["assignment"]
    kullanim_adi = {"train": "egitim", "val": "kalibrasyon", "test": "test"}
    oturum_adi = {"train": "itu-e", "val": "itu-k", "test": "itu-t"}
    gruplar = defaultdict(list)
    for s in g["segments"]:
        gruplar[s["group"]].append(s["file"])
    baslangic = {f"drone_interval_{iv['group_id']:02d}": int(iv["start_s"]) for iv in g["intervals"]}
    for i, (grup, dosyalar) in enumerate(sorted(gruplar.items())):
        dosyalar.sort()
        bolumler = {atama[f] for f in dosyalar}
        assert len(bolumler) == 1, (grup, bolumler)  # yayıncının bölümü grup düzeyinde
        bolum = bolumler.pop()
        parca = [wavfile.read(str(kok / f))[1].astype(np.float32) / 32768 for f in dosyalar]
        h = len(parca[0]) // 2
        x = yeniden_ornekle(np.concatenate([parca[0]] + [b[h:] for b in parca[1:]]), 22050)
        sinif = "drone" if grup.startswith("drone") else "ortam"
        y.yaz(x, sinif, oturum_adi[bolum], "20260910", baslangic.get(grup, 20000 + 100 * i), kullanim_adi[bolum],
              mesafe_m="", ortam="dis", kaynak="itu_aris_ccby",
              aciklama="ITU ARIS Lab. Acoustic Drone Dataset, CC BY 4.0, doi:10.5281/zenodo.22682339")


def svan(kok: Path, y: Yazici):
    for onek, sinif in (("DRONE", "drone"), ("HELICOPTER", "helikopter"), ("BACKGROUND", "ortam")):
        for i, f in enumerate(sorted(kok.glob(f"{onek}_*.wav"))):
            y.yaz(oku(f), sinif, "svan", "20200516", 3600 + 60 * i, "test", ortam="dis", kaynak="svanstrom_cc0",
                  aciklama="Svanstrom drone detection dataset, CC0, doi:10.5281/zenodo.5500576")


_KIELCE_DRONE = re.compile(r"X[46]_D(\d+)_", re.I)
_KIELCE_KONUM = re.compile(r"_(\d+)m_(\d+)m_", re.I)


def kielce(kok: Path, y: Yazici):
    dosyalar = sorted(p for p in kok.rglob("*") if p.suffix.lower() == ".wav" and "OLYMPUS" in str(p).upper()
                      and "sekwencja" not in p.name.lower())
    if not dosyalar:
        raise SystemExit(f"{kok}: OLYMPUSLS11 altında wav yok")
    for i, f in enumerate(dosyalar):
        m = _KIELCE_DRONE.search(str(f))
        if not m:
            print(f"  atlandı (drone numarası yok): {f}")
            continue
        d = int(m.group(1))
        k = _KIELCE_KONUM.search(f.name)
        yukseklik, yatay = (int(k.group(1)), int(k.group(2))) if k else (None, None)
        mesafe = round((yukseklik ** 2 + yatay ** 2) ** 0.5) if k else ""
        konum = f"h{yukseklik}y{yatay}" if k else "x"
        y.yaz(oku(f), "drone", f"kie-d{d:02d}-{konum}", KIELCE_TARIH[KIELCE_SAHA[d]], 7200 + 30 * i,
              kielce_kullanim(d), mesafe_m=mesafe, ortam=f"dis_{KIELCE_SAHA[d]}", kaynak="kielce_ccby",
              aciklama="Kielce UAV dataset (OLYMPUSLS11, komut dizileri hariç), CC BY 4.0, doi:10.5281/zenodo.15190811")


DDL_KALIBRASYON = {"290321-T008", "310321-T004", "310321-T009", "310321-T012", "310321-T025", "310321-T027"}
DDL_TEST = {"310321-T007", "310321-T011", "310321-T013", "310321-T014", "310321-T026", "310321-T029",
            "310321-T030", "310321-T031", "310321-T032", "310321-T033", "310321-T034", "310321-T035"}
_DDL = re.compile(r"^(\d{6})-T(\d{3})_(\d{8})(\d{6})_(mini|pro4)_\d{6}_r(\d{3})_h(\d{3})\.wav$")


def ddl(kok: Path, y: Yazici):
    gruplar = defaultdict(list)
    for f in sorted(kok.rglob("*.wav")):
        m = _DDL.match(f.name)
        if m:
            gruplar[f"{m.group(1)}-T{m.group(2)}"].append((f, m))
    if not gruplar:
        raise SystemExit(f"{kok}: ddl_indir.py çıktısı yok")
    for tur, dosyalar in sorted(gruplar.items()):
        kullanim = "kalibrasyon" if tur in DDL_KALIBRASYON else "test" if tur in DDL_TEST else "egitim"
        egik = [(int(m.group(6)) ** 2 + int(m.group(7)) ** 2) ** 0.5 for _, m in dosyalar]
        mesafe = int(round(float(np.median(egik)), -1))  # oturumlar.csv oturum başına tek mesafe tutar
        for f, m in dosyalar:
            hms = m.group(4)
            saniye = int(hms[:2]) * 3600 + int(hms[2:4]) * 60 + int(hms[4:])
            y.yaz(oku(f), "drone", f"ddl-{tur.lower()}", m.group(3), saniye, kullanim, mesafe_m=mesafe,
                  ortam="dis_surrey", kaynak="ddl_surrey_ccby",
                  aciklama=f"DDL Surrey ({m.group(5).upper()}), CC BY 4.0, doi:10.5281/zenodo.6459183")


FLIP_DRONE = {"batch-20260425": "egitim", "batch-20260427": "egitim", "batch-20260513": "egitim",
              "batch-20260525": "egitim", "batch-20260701": "egitim", "batch-20260517": "kalibrasyon",
              "batch-20260522": "test", "batch-20260702": "test"}
FLIP_YOK = {  # scene_type: (sinif, kullanim)
    "urban_crossroad": ("ortam", "egitim"), "quiet_indoor": ("ortam", "egitim"),
    "campus_gate_traffic": ("ortam", "kalibrasyon"),
    "campus_roundabout": ("ortam", "test"), "wind_in_trees": ("ortam", "test"),
    "replayed_drill_power_tool": ("matkap", "egitim"), "replayed_engine_starting": ("motor", "egitim"),
    "replayed_engine_steady": ("motor", "egitim"), "replayed_mechanical_fan": ("fan", "egitim"),
    "replayed_bus": ("trafik", "egitim"),
    "replayed_fixed_wing_aircraft": ("ucak", "test"), "replayed_motorcycle": ("motosiklet", "test"),
    "replayed_insect": ("bocek", "test"), "replayed_siren_alarm": ("siren", "test"),
}


def flip(kok: Path, y: Yazici):
    kayitlar = list(csv.DictReader(open(kok / "recordings.csv", encoding="utf-8-sig")))
    adsiz = sorted(r["recording_id"] for r in kayitlar if r["scene_type"] == "real_background")
    for i, r in enumerate(kayitlar):
        f = kok / f"{r['recording_id']}.wav"
        if not f.exists():
            continue
        sahne = r["scene_type"]
        if r["has_uav"] == "true":
            sinif, kullanim = "drone", FLIP_DRONE[r["acquisition_batch_id"]]
            oturum = (f"flip-{r['acquisition_batch_id'][6:]}-d{float(r['horizontal_distance_m']):03.0f}"
                      f"h{float(r['height_m']):03.0f}")
            mesafe = round((float(r["horizontal_distance_m"]) ** 2 + float(r["height_m"]) ** 2) ** 0.5)
            ortam = "dis_sessiz" if sahne == "quiet_outdoor" else "dis_kent"
        elif sahne == "real_background":
            j = adsiz.index(r["recording_id"])
            sinif, kullanim = "ortam", ("egitim" if j < 6 else "kalibrasyon" if j < 9 else "test")
            oturum, mesafe, ortam = f"flip-arka-{j:02d}", "", "dis"
        elif sahne in FLIP_YOK:
            sinif, kullanim = FLIP_YOK[sahne]
            oturum = f"flip-{sahne.replace('replayed_', 'hop-').replace('_', '-')}"
            mesafe, ortam = "", "dis_hoparlor" if sahne.startswith("replayed") else "dis"
        else:
            print(f"  atlandı: {r['recording_id']} ({sahne})")
            continue
        tarih = r["recording_id"].split("-")[1]
        tarih = tarih if tarih.isdigit() else "20261001"
        y.yaz(oku(f), sinif, oturum, tarih, 3600 + 120 * i, kullanim, mesafe_m=mesafe, ortam=ortam,
              kaynak="flip16_ccby",
              aciklama="16-Channel Acoustic Dataset (DJI Flip), tek kanal, CC BY 4.0, doi:10.5281/zenodo.23613504")


EGITIM_FREESOUND = ("fon", "fan", "supurge", "klima")


def freesound(tanim: str, y: Yazici):
    sinif, kullanim = tanim.split(":")
    from kayitlar import VERI
    kok = VERI / "freesound"
    liste = kok / sinif / "liste.csv"
    if not liste.exists():
        raise SystemExit(f"{liste} yok: önce python training/freesound_indir.py {sinif} --nc-haric")
    egitim_yazar = set()
    for e in EGITIM_FREESOUND:
        if (kok / e / "liste.csv").exists():
            egitim_yazar |= {r["yazar"] for r in csv.DictReader(open(kok / e / "liste.csv", encoding="utf-8"))
                             if r["durum"] == "tamam"}
    esc = set()
    esc_csv = VERI / "esc50" / "meta" / "esc50.csv"
    if esc_csv.exists():
        esc = {r["src_file"] for r in csv.DictReader(open(esc_csv, encoding="utf-8"))}
    elif kullanim == "test":
        print(f"UYARI: {esc_csv} yok; ESC-50 ile örtüşme denetlenemedi")
    alinan = atlanan = 0
    for i, r in enumerate(csv.DictReader(open(liste, encoding="utf-8"))):
        if r["durum"] != "tamam":
            continue
        lisans_uygun = fs_uygun(r["lisans"])
        if not lisans_uygun or r["id"] in esc or (kullanim == "test" and r["yazar"] in egitim_yazar):
            atlanan += 1
            continue
        y.yaz(oku(kok / sinif / f"{r['id']}.wav"), sinif, f"fs-{sinif.replace('_', '-')}", "20260101", 600 + 60 * i, kullanim,
              ortam="dis", kaynak="freesound",
              aciklama=f"Freesound, klip başına CC0/CC-BY; yazar ve adresler {sinif}/liste.csv")
        alinan += 1
    print(f"freesound/{sinif}: {alinan} klip alındı, {atlanan} atlandı (lisans / ESC-50 / eğitim yazarı)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--itu", type=Path)
    ap.add_argument("--svan", type=Path)
    ap.add_argument("--kielce", type=Path)
    ap.add_argument("--ddl", type=Path, help="training/ddl_indir.py hedef klasörü")
    ap.add_argument("--flip", type=Path, help="training/flip_indir.py hedef klasörü")
    ap.add_argument("--freesound", action="append", default=[], help="SINIF:KULLANIM, ör. helikopter:test")
    ap.add_argument("--kuru", action="store_true")
    a = ap.parse_args()
    y = Yazici(a.kuru)
    if a.itu:
        itu(a.itu, y)
    if a.svan:
        svan(a.svan, y)
    if a.kielce:
        kielce(a.kielce, y)
    if a.ddl:
        ddl(a.ddl, y)
    if a.flip:
        flip(a.flip, y)
    for t in a.freesound:
        freesound(t, y)
    if not y.sayi:
        ap.error("en az bir kaynak verin")
    print(f"{y.sayi} kayıt -> {KAYIT_DIZINI}")
    print(f"{'kaynak':<16}{'kullanim':<13}{'sinif':<12}{'dakika':>8}")
    for (kaynak, kullanim, sinif), s in sorted(y.sure.items()):
        print(f"{kaynak:<16}{kullanim:<13}{sinif:<12}{s / 60:8.1f}")
    y.csv_guncelle()


if __name__ == "__main__":
    main()
