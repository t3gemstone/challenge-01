#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
met_indir.py - Metropolitan Museum (Met) Open Access koleksiyonundaki
ebru / ebrulu kağıt görsellerini indirir.

Met'in Open Access görselleri CC0'dır (kamu malı): serbestçe kullanılabilir,
yine de kaynak göstermek iyi bir alışkanlıktır.

Ek paket gerekmez (yalnızca Python 3.8+).

Kullanım:
    python met_indir.py              # hepsini indir
    python met_indir.py --deneme     # sadece 5 eser (hızlı deneme)

Görseller ebru_indir.py ile AYNI klasörlere (ebru_veri/<sinif>/) "met_" ön ekiyle
iner; böylece elle ayırmayı tek yerden yaparsın. Lisans listesi ayrı yazılır:
    ebru_veri/met_lisanslar.csv ve ebru_veri/MET_LISANSLAR.md
Tekrar çalıştırırsan indirilmiş dosyaları atlar.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://collectionapi.metmuseum.org/public/collection"
USER_AGENT = ("Mozilla/5.0 (compatible; EbruEgitimVerisiBetigi/1.1; "
              "egitim amacli tek seferlik indirme)")
BEKLEME = 1.0   # istekler arası saniye

# (aranacak kelime, bölüm). "marbled" tek başına tüm müzede binlerce seramik/cam
# sonucu verdiği için yalnızca İslam Sanatı bölümünde (14) aranır.
ARAMALAR = [("marbled paper", None), ("ebru", None), ("abru", None),
            ("marbled", 14), ("marbling", 14)]

# Ebrulu kağıt olmayan eserleri elemek için (seramik, cam, çini, kutu vb.)
ELENECEK = ["glass", "stonepaste", "earthenware", "ceramic", "porcelain", "stoneware",
            "papier-m", "papier mâché", "lacquer", "creamware", "agate", "jade",
            "bronze", "textile", "glaze", "slip"]

SINIFLAR = ["battal", "gelgit", "tarak", "sal", "bulbul_yuvasi", "cicekli", "hatip", "belirsiz"]
ANAHTAR = [
    ("hatip",         ["hatip", "hatib"]),
    ("cicekli",       ["flower", "floral", "tulip", "carnation", "poppy", "rose", "blossom"]),
    ("bulbul_yuvasi", ["nightingale", "snail"]),
    ("sal",           ["shawl", "peacock", "bouquet"]),
    ("gelgit",        ["gel-git", "gelgit"]),
    ("tarak",         ["combed", "comb pattern", "nonpareil"]),
    ("battal",        ["battal", "stone marbl", "turkish marbl"]),
]


def http_oku(url, dosyaya=None, deneme_sayisi=8):
    bekle = 5
    for deneme in range(deneme_sayisi):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                       "Accept": "application/json, image/*"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if dosyaya is None:
                    return r.read()
                with open(dosyaya + ".part", "wb") as f:
                    while True:
                        parca = r.read(1 << 16)
                        if not parca:
                            break
                        f.write(parca)
                os.replace(dosyaya + ".part", dosyaya)
                return None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (403, 429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After", "")
                sure = min(max(int(ra) if ra.isdigit() else bekle, bekle), 300)
                print(f"  ... sunucu cevap vermedi (HTTP {e.code}), {sure} sn bekleniyor "
                      f"({deneme + 1}/{deneme_sayisi})")
                time.sleep(sure)
                bekle = min(bekle * 2, 300)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f"  ... bağlantı hatası ({e}), {bekle} sn bekleniyor")
            time.sleep(bekle)
            bekle = min(bekle * 2, 300)
    raise RuntimeError("Met sunucusu çok kez hata verdi. Birkaç dakika sonra tekrar "
                       "çalıştır, kaldığı yerden devam eder.")


def json_al(url):
    veri = http_oku(url)
    time.sleep(BEKLEME)
    return json.loads(veri.decode("utf-8")) if veri else None


def kimlikleri_topla():
    kimlikler = []
    for q, bolum in ARAMALAR:
        offset = 0
        while True:
            url = (f"{API}/v1.1/search?hasImages=true&limit=100&offset={offset}"
                   + (f"&departmentId={bolum}" if bolum else "")
                   + "&q=" + urllib.parse.quote(q))
            v = json_al(url) or {}
            ids = v.get("objectIDs") or []
            print(f"  '{q}': {offset + len(ids)} / {v.get('total', 0)}")
            for i in ids:
                if i not in kimlikler:
                    kimlikler.append(i)
            offset += 100
            if not ids or offset >= (v.get("total") or 0):
                break
    return kimlikler


def ebrulu_kagit_mi(o):
    if not o or not o.get("isPublicDomain") or not o.get("primaryImage"):
        return False
    metin = " ".join([o.get("title", ""), o.get("medium", ""), o.get("objectName", ""),
                      o.get("classification", "")]).lower()
    if not any(k in metin for k in ["marbl", "ebru", "abru"]):
        return False
    if "paper" not in metin and "folio" not in metin and "album" not in metin:
        return False
    return not any(k in (o.get("medium", "") + " " + o.get("classification", "")).lower()
                   for k in ELENECEK)


def sinif_tahmin(o):
    metin = " ".join([o.get("title", ""), o.get("medium", "")]).lower()
    for sinif, kelimeler in ANAHTAR:
        if any(k in metin for k in kelimeler):
            return sinif
    return "belirsiz"


def main():
    p = argparse.ArgumentParser(description="Met Open Access ebru görsellerini indirir.")
    p.add_argument("--cikti", default="ebru_veri")
    p.add_argument("--deneme", action="store_true", help="sadece 5 eserle deneme")
    a = p.parse_args()
    for s in SINIFLAR:
        os.makedirs(os.path.join(a.cikti, s), exist_ok=True)

    print("1/2 Met koleksiyonunda aranıyor...")
    kimlikler = kimlikleri_topla()
    print(f"   {len(kimlikler)} aday eser bulundu, ebrulu kağıt olanlar seçiliyor...")

    print("2/2 Eser bilgileri ve görseller indiriliyor...")
    satirlar, sayac = [], {s: 0 for s in SINIFLAR}
    for n, oid in enumerate(kimlikler, 1):
        if a.deneme and len(satirlar) >= 5:
            break
        o = json_al(f"{API}/v1/objects/{oid}")
        if not ebrulu_kagit_mi(o):
            continue
        ad = f"met_{oid}_" + re.sub(r"[^\w\-]+", "_", o.get("title", ""))[:60].strip("_") + ".jpg"
        mevcut = [s for s in SINIFLAR if os.path.exists(os.path.join(a.cikti, s, ad))]
        sinif = mevcut[0] if mevcut else sinif_tahmin(o)
        if not mevcut:
            url = o.get("primaryImageSmall") or o.get("primaryImage")
            try:
                http_oku(url, dosyaya=os.path.join(a.cikti, sinif, ad))
                time.sleep(BEKLEME)
            except Exception as e:
                print(f"  ! {ad} indirilemedi: {e}")
                continue
        sayac[sinif] += 1
        print(f"  [{n}/{len(kimlikler)}] {sinif:14s} {ad}")
        satirlar.append({"dosya": ad, "on_sinif": sinif, "eser": o.get("title", ""),
                         "ulke": o.get("country", "") or o.get("culture", ""),
                         "tarih": o.get("objectDate", ""), "teknik": o.get("medium", ""),
                         "lisans": "CC0 (Met Open Access)", "kaynak": o.get("objectURL", "")})

    with open(os.path.join(a.cikti, "met_lisanslar.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()) if satirlar else ["dosya"])
        w.writeheader()
        w.writerows(satirlar)
    with open(os.path.join(a.cikti, "MET_LISANSLAR.md"), "w", encoding="utf-8") as f:
        f.write("## The Metropolitan Museum of Art (Open Access, CC0)\n\n")
        f.write("| Dosya | Eser | Ülke | Tarih | Kaynak |\n|---|---|---|---|---|\n")
        for s in satirlar:
            t = lambda x: str(x).replace("|", "/")
            f.write(f"| {t(s['dosya'])} | {t(s['eser'])} | {t(s['ulke'])} | {t(s['tarih'])} | {s['kaynak']} |\n")

    print("\nÖn ayrım sonucu (Met):")
    for s in SINIFLAR:
        print(f"  {s:14s} {sayac[s]}")
    print("\nBitti. Lisans listesi: met_lisanslar.csv ve MET_LISANSLAR.md")
    print("Not: Met görsellerinin çoğu hat levhası ya da minyatür kenarı. Sadece ebrulu kısmı kırp.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDurduruldu. Tekrar çalıştırırsan kaldığı yerden devam eder.")
        sys.exit(1)
    except RuntimeError as e:
        print(f"\nHATA: {e}")
        sys.exit(1)
