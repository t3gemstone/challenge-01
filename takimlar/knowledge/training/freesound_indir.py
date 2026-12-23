"""Freesound'dan sınıf bazında ses indirir (API anahtarı gerekmez).

Klipleri bulmak için WavCaps'in Freesound meta verisini kullanır (HF: cvssp/WavCaps, 262 bin klip;
başlık, açıklama, etiket). Eşleşme yalnızca kayıt sahibinin yazdığı etiketlere ve açıklamaya göre yapılır,
WavCaps'in otomatik açıklamaları (caption) kullanılmaz. Her klibin lisansı ve önizleme adresi Freesound
sayfasından okunur. Önizleme (128 kbps mp3) 16 kHz mono WAV'a çevrilerek kaydedilir.

Çıktı: VERI_DIZINI/freesound/<sinif>/<id>.wav ve VERI_DIZINI/freesound/<sinif>/liste.csv
       (id, yazar, lisans, süre, adres): README'deki lisans/atıf tablosu buradan üretilir.

Kullanım:
    python training/freesound_indir.py fon
    python training/freesound_indir.py fon fan supurge klima        # sınıf başına en fazla 250 klip
    python training/freesound_indir.py fan --en-fazla 0 --nc-haric  # sınırsız, CC BY-NC klipleri atla
"""
from __future__ import annotations

from izinli import fs_uygun
import argparse
import csv
import io
import json
import os
import re
import sys
import time
import urllib.request
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO_KOKU = Path(__file__).resolve().parents[3]
VERI = Path(os.environ.get("VERI_DIZINI", REPO_KOKU.parent / "data"))
META_URL = "https://huggingface.co/datasets/cvssp/WavCaps/resolve/main/json_files/FreeSound/fsd_final.json"
SR = 16000

# sınıf -> kullanıcı etiketi/açıklamasında aranacak desen
DESENLER = {
    "fon": r"hair[\s\-_]?dr[yi]er|blow[\s\-_]?dr[yi]er|hairdryer|blowdryer|haartrockner|secador|s[eè]che[\s\-]cheveux|f[oö]hn",
    "fan": r"\b(electric|desk|ceiling|table|room|floor|standing|box|pedestal|oscillating)[\s\-_]?fan\b|\bventilator\b",
    "supurge": r"vacuum[\s\-_]?cleaner|\bhoover(ing)?\b|\bvacuuming\b",
    "klima": r"air[\s\-_]?condition(er|ing)|\bhvac\b",
    # Test setinin drone kısmı için (hoparlörden çalıp kendi mikrofonumuzla kaydetmek): yalnızca uçan araç
    # anlamındaki "drone". Kullanmadan önce DADS'ta olmadığı denetlenir:
    #   python training/sizinti_kontrol.py klasor --yol <VERI>/freesound/drone --havuz dads_drone
    # Önerilen: python training/freesound_indir.py drone --nc-haric --en-fazla 80
    "drone": r"quadcopter|quadrocopter|multicopter|multi[\s\-_]?rotor|hexacopter|octocopter|\bdji\b|\bmavic\b"
             r"|\buav\b|\bfpv\b|\bdrone\b.{0,40}\b(fly|flying|flight|hover|hovering|propeller|rotor|motor)",
    # Dış ortamın drone'a benzeyen sesleri: TEST setinin drone-olmayan kısmı (training/acik_veri_hazirla.py
    # --freesound ... :test). Eğitimde kullanılan Freesound yazarları ve ESC-50 kayıtları orada çıkarılır.
    # Önerilen: python training/freesound_indir.py helikopter ucak cim_bicme motosiklet bocek trafik \
    #               --nc-haric --en-fazla 40 --en-uzun-sn 120
    "helikopter": r"\bhelicopters?\b|\bchopper\b.{0,30}\b(fly|flying|overhead|pass)",
    "ucak": r"\b(air ?plane|aeroplane|aircraft|jet|propeller plane|cessna)s?\b.{0,40}"
            r"\b(fly|flying|flyby|fly-by|overhead|pass|passing|take ?off|landing)",
    "cim_bicme": r"lawn[\s\-_]?mower|grass[\s\-_]?(cutter|trimmer)|\bstrimmer\b|weed[\s\-_]?eater|leaf[\s\-_]?blower",
    "motosiklet": r"\bmotorcycles?\b|\bmotorbikes?\b|\bmopeds?\b|\bscooter\b.{0,30}\b(engine|pass|ride)",
    "bocek": r"\b(bees?|wasps?|hornets?|mosquito(es)?|flies|insects?)\b.{0,30}\bbuzz|\bbuzzing\b.{0,30}"
             r"\b(bees?|wasps?|insects?|mosquito)",
    "trafik": r"\btraffic\b|\bhighway\b|\bmotorway\b|\broad noise\b",
}
# Freesound'da "drone" çoğunlukla müzikal uzun ton demek; bu kelimeler geçen klipler alınmaz.
# Konuşma/insan sesi geçen klipler de alınmaz (kişisel veri; test setine konuşma girmemeli).
HARIC = re.compile(r"\bmusic|synth|\bpad\b|ambient drone|\bloop\b|\bvoices?\b|\bspeech\b|\btalk(ing)?\b"
                   r"|\bconversation\b|\bpeople\b|\bcrowd\b|\bchild(ren)?\b|\bkids?\b|\bsinging\b|\bvocal", re.I)
UA = {"User-Agent": "Mozilla/5.0 (veri-indirme betigi)"}


def getir(url: str, deneme: int = 3) -> bytes:
    for i in range(deneme):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:
            if i == deneme - 1:
                raise
            time.sleep(3 * (i + 1))
    raise RuntimeError


def meta_yukle() -> list[dict]:
    yol = VERI / "freesound" / "wavcaps_fsd_final.json"
    if not yol.exists():
        print("WavCaps Freesound meta verisi indiriliyor (~150 MB)...")
        yol.parent.mkdir(parents=True, exist_ok=True)
        yol.write_bytes(getir(META_URL))
    return json.load(open(yol, encoding="utf-8"))["data"]


def sayfa_bilgisi(fs_id: str) -> tuple[str, str]:
    """(önizleme mp3 adresi, lisans adresi)"""
    html = getir(f"https://freesound.org/s/{fs_id}/").decode("utf-8", "replace")
    on = re.search(r'https://cdn\.freesound\.org/previews/[^"]+-hq\.mp3', html)
    lis = re.search(r'title="Go to the full license text" href="([^"]+)"', html)
    if not on or not lis:
        raise ValueError("sayfada önizleme/lisans bulunamadı")
    return on.group(0), lis.group(1)


def lisans_adi(url: str) -> str:
    if "publicdomain/zero" in url:
        return "CC0-1.0"
    m = re.search(r"licenses/([a-z\-+]+)/([\d.]+)", url)
    return f"CC-{m.group(1).upper()}-{m.group(2)}" if m else url


def wav_yaz(mp3: bytes, hedef: Path) -> float:
    x, sr = sf.read(io.BytesIO(mp3), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    sf.write(hedef, x, SR, subtype="PCM_16")
    return len(x) / SR


def indir(sinif: str, meta: list[dict], nc_haric: bool, en_fazla: int = 0, en_uzun_sn: float = 0) -> None:
    desen = re.compile(DESENLER[sinif], re.I)

    def metin(x: dict) -> str:
        t = x.get("tags")
        return (" ".join(t) if isinstance(t, list) else str(t)) + " " + str(x.get("description", ""))

    adaylar = [x for x in meta if desen.search(metin(x)) and not HARIC.search(metin(x))]
    if en_uzun_sn:
        adaylar = [x for x in adaylar if float(x.get("duration") or 0) <= en_uzun_sn]
    if en_fazla and len(adaylar) > en_fazla:
        # çeşitlilik için sırayla her yazardan bir klip (yazar başına 1., sonra 2. klip ...), tohum sabit
        rng = np.random.default_rng(0)
        yazarlar: dict[str, list[dict]] = {}
        for x in rng.permutation(np.array(adaylar, dtype=object)):
            yazarlar.setdefault(x["author"], []).append(x)
        sirali, tur = [], 0
        while len(sirali) < en_fazla:
            ek = [k[tur] for k in yazarlar.values() if len(k) > tur]
            if not ek:
                break
            sirali.extend(ek)
            tur += 1
        adaylar = sirali[:en_fazla]
    hedef = VERI / "freesound" / sinif
    hedef.mkdir(parents=True, exist_ok=True)
    liste_yolu = hedef / "liste.csv"
    eski = {}
    if liste_yolu.exists():
        eski = {r["id"]: r for r in csv.DictReader(open(liste_yolu, encoding="utf-8"))}
    print(f"[{sinif}] {len(adaylar)} aday ({len(eski)} tanesi daha önce işlendi)")

    satirlar = dict(eski)
    if nc_haric:
        for r in satirlar.values():
            if r["durum"] == "tamam" and not fs_uygun(r["lisans"]):
                r["durum"] = "lisans_atlandi"
    for k, x in enumerate(adaylar, 1):
        fs_id = str(x["id"])
        if fs_id in eski:
            continue
        try:
            on, lis = sayfa_bilgisi(fs_id)
            ad = lisans_adi(lis)
            if nc_haric and not fs_uygun(ad):
                satirlar[fs_id] = dict(id=fs_id, yazar=x["author"], lisans=ad, sure="", durum="nc_atlandi",
                                       adres=f"https://freesound.org/s/{fs_id}/")
                continue
            sure = wav_yaz(getir(on), hedef / f"{fs_id}.wav")
            satirlar[fs_id] = dict(id=fs_id, yazar=x["author"], lisans=ad, sure=f"{sure:.1f}", durum="tamam",
                                   adres=f"https://freesound.org/s/{fs_id}/")
            print(f"  {k}/{len(adaylar)} {fs_id} {ad} {sure:.0f}s", flush=True)
        except Exception as e:  # silinmiş klip vb.
            satirlar[fs_id] = dict(id=fs_id, yazar=x["author"], lisans="", sure="", durum=f"hata: {e}"[:80],
                                   adres=f"https://freesound.org/s/{fs_id}/")
            print(f"  {k}/{len(adaylar)} {fs_id} HATA {e}", flush=True)
        time.sleep(1.0)  # sunucuya nazik davran
        if k % 10 == 0:
            yaz(liste_yolu, satirlar)
    yaz(liste_yolu, satirlar)
    tamam = [r for r in satirlar.values() if r["durum"] == "tamam"]
    print(f"[{sinif}] {len(tamam)} klip, {sum(float(r['sure']) for r in tamam) / 60:.1f} dk -> {hedef}")


def yaz(yol: Path, satirlar: dict) -> None:
    with open(yol, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "yazar", "lisans", "sure", "durum", "adres"])
        w.writeheader()
        w.writerows(satirlar.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("siniflar", nargs="+", choices=list(DESENLER))
    ap.add_argument("--en-fazla", type=int, default=250, help="sınıf başına en fazla klip (0 = sınırsız)")
    ap.add_argument("--en-uzun-sn", type=float, default=0, help="bundan uzun klipleri atla (0 = sınırsız; sunucu yavaş)")
    ap.add_argument("--nc-haric", action="store_true", help="yalnız CC0 veya CC BY kabul et")
    a = ap.parse_args()
    meta = meta_yukle()
    for s in a.siniflar:
        indir(s, meta, a.nc_haric, a.en_fazla, a.en_uzun_sn)


if __name__ == "__main__":
    sys.exit(main())
