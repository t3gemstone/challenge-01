"""Elle seçilmiş Freesound kliplerini kimlik listesiyle indirir (v6: küçük drone'lar ve zor negatifler).

Klipler 18 Aralık'ta başlık, açıklama ve etiketleri okunarak seçildi (WavCaps meta verisi ve Freesound araması).
Her klibin lisansı indirme anında Freesound sayfasından yeniden okunur; yalnız CC0 ve CC BY alınır
(izinli.fs_uygun). Önizleme (128 kbps mp3) 16 kHz mono WAV'a çevrilir.

Çıktı: VERI_DIZINI/freesound/<sinif>/<id>.wav ve liste.csv (id, yazar, lisans, sure, durum, adres, not)

Kullanım:
    python training/freesound_id_indir.py              # iki sınıf
    python training/freesound_id_indir.py drone_ek
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from freesound_indir import VERI, getir, lisans_adi, sayfa_bilgisi, wav_yaz
from izinli import fs_uygun

# id -> kısa not (başlık/etiketten; drone tipi)
LISTELER = {
    "drone_ek": {
        # 18 Aralık lisans kontrolünden geçenler
        "387986": "DCPoke Phantom 4 geçiş", "387987": "DCPoke Phantom 4 geçiş", "387989": "DCPoke Phantom 4 geçiş",
        "387990": "DCPoke Phantom 4 geçiş", "263022": "Phantom 2", "321687": "quadcopter", "321688": "quadcopter",
        "321689": "quadcopter (konuşma var, parça ayıklanır)", "383904": "drone uçuş", "383852": "drone uçuş",
        "246351": "Parrot AR", "537597": "UAV devriye", "537598": "UAV devriye", "264853": "hexacopter",
        "264854": "hexacopter", "332036": "quadcopter", "250084": "quadcopter", "250085": "quadcopter",
        "250086": "quadcopter", "425246": "drone", "522673": "Mavic 2 Pro dış mekân", "456139": "drone",
        "524331": "5 inç FPV", "578270": "drone", "365428": "drone", "545161": "drone", "552685": "drone",
        "614345": "drone", "545387": "drone", "616123": "drone", "557124": "drone",  # 621251 RC helikopter, alınmadı
        "545162": "drone", "337742": "drone",
        # 18 Aralık yeni arama
        "387984": "DCPoke Phantom 4", "387985": "DCPoke Phantom 4", "387988": "DCPoke Phantom 4",
        "386702": "drone", "343366": "drone", "249408": "Hubsan küçük drone", "459477": "drone",
        "470127": "drone", "537236": "drone", "537241": "drone", "569665": "drone", "579099": "drone",
        "635853": "drone", "636129": "drone", "659975": "drone", "677833": "Tiny Hawk 2 mikro FPV",
        "683296": "DJI Mini 2", "683298": "DJI Mini 2", "683300": "DJI Mini 2", "705518": "Parrot Anafi AI",
        "706891": "DJI Mini 3", "762896": "drone", "803098": "drone", "822500": "drone",
        "854352": "qubodup drone", "854466": "qubodup drone", "854646": "qubodup drone", "874263": "drone",
    },
    "zor_negatif": {
        "106783": "helikopter", "131046": "helikopter", "160613": "helikopter",
        "167069": "uçak", "266307": "uçak", "769717": "uçak", "697379": "scooter",
    },
}


def yazar(fs_id: str) -> str:
    html = getir(f"https://freesound.org/s/{fs_id}/").decode("utf-8", "replace")
    m = re.search(r'href="/people/([^/"]+)/"', html)
    return m.group(1) if m else ""


def indir(sinif: str) -> None:
    hedef = VERI / "freesound" / sinif
    hedef.mkdir(parents=True, exist_ok=True)
    liste_yolu = hedef / "liste.csv"
    eski = {r["id"]: r for r in csv.DictReader(open(liste_yolu, encoding="utf-8"))} if liste_yolu.exists() else {}
    def bir(fs_id: str, notu: str) -> dict:
        adres = f"https://freesound.org/s/{fs_id}/"
        if fs_id in eski and eski[fs_id]["durum"] in ("tamam", "lisans_atlandi"):
            return eski[fs_id]
        try:
            on, lis = sayfa_bilgisi(fs_id)
            ad = lisans_adi(lis)
            kim = yazar(fs_id)
            if not fs_uygun(ad):
                print(f"  {fs_id} {ad} atlandı", flush=True)
                return dict(id=fs_id, yazar=kim, lisans=ad, sure="", durum="lisans_atlandi", adres=adres, not_=notu)
            wav = hedef / f"{fs_id}.wav"
            if wav.exists() and wav.stat().st_size > 44:  # önceki yarım kalan koşudan
                sure = (wav.stat().st_size - 44) / 2 / 16000
            else:
                sure = wav_yaz(getir(on), wav)
            print(f"  {fs_id} {kim} {ad} {sure:.0f}s", flush=True)
            return dict(id=fs_id, yazar=kim, lisans=ad, sure=f"{sure:.1f}", durum="tamam", adres=adres, not_=notu)
        except Exception as e:  # noqa: BLE001
            print(f"  {fs_id} HATA {e}", flush=True)
            return dict(id=fs_id, yazar="", lisans="", sure="", durum=f"hata: {e}"[:80], adres=adres, not_=notu)

    with ThreadPoolExecutor(4) as havuz:
        sonuc = list(havuz.map(lambda kv: bir(*kv), LISTELER[sinif].items()))
    satirlar = {r["id"]: r for r in sonuc}
    with open(liste_yolu, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "yazar", "lisans", "sure", "durum", "adres", "not"])
        w.writeheader()
        for r in satirlar.values():
            r = dict(r)
            r["not"] = r.pop("not_", r.get("not", ""))
            w.writerow(r)
    tamam = [r for r in satirlar.values() if r["durum"] == "tamam"]
    print(f"{sinif}: {len(tamam)}/{len(satirlar)} klip, {sum(float(r['sure']) for r in tamam) / 60:.1f} dk")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("siniflar", nargs="*", help=f"seçenekler: {', '.join(LISTELER)} (boş: hepsi)")
    siniflar = ap.parse_args().siniflar or list(LISTELER)
    if set(siniflar) - set(LISTELER):
        ap.error(f"bilinmeyen sınıf: {set(siniflar) - set(LISTELER)}")
    for s in siniflar:
        indir(s)


if __name__ == "__main__":
    sys.exit(main())
