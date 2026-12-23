#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
harvard_indir.py - Harvard Art Museums koleksiyonundaki ebru / ebrulu kağıt
görsellerini indirir.

LİSANS UYARISI: Harvard görselleri yalnızca ticari olmayan eğitim / araştırma
amaçlı kullanılabilir. Model eğitiminde kullanabilirsin ama görselleri GitHub
reposuna KOYMA. README'de kaynak olarak "creditline" bilgisini göster.

API anahtarı (API key): Harvard'ın verdiği, sana özel bir şifre gibi düşün.
Betiğin içine YAZILMAZ. Betik anahtarı şu sırayla arar:
  1) HARVARD_API_KEY adlı ortam değişkeni
  2) bulamazsa çalışırken sana sorar (yazarken ekranda görünmez)

Kullanım:
    python harvard_indir.py --deneme     # sadece 5 eser
    python harvard_indir.py              # hepsi

Görseller ebru_veri/<sinif>/ klasörlerine "harvard_" ön ekiyle iner.
Lisans listesi: ebru_veri/harvard_lisanslar.csv ve HARVARD_LISANSLAR.md
Tekrar çalıştırırsan indirilmiş dosyaları atlar.
"""

import argparse
import csv
import getpass
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.harvardartmuseums.org/object"
USER_AGENT = "Mozilla/5.0 (compatible; EbruEgitimVerisiBetigi/1.2; egitim amacli tek seferlik indirme)"
BEKLEME = 1.0
GENISLIK = 1024

ARAMALAR = ["marbled", "marbling", "ebru", "abru"]

ELENECEK = ["glass", "stonepaste", "earthenware", "ceramic", "porcelain", "stoneware",
            "papier-m", "lacquer", "creamware", "agate", "jade", "bronze", "textile",
            "glaze", "slip", "vessel", "sculpture", "coin"]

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
            req = urllib.request.Request(url, headers={
                "User-Agent": USER_AGENT,
                "Accept": "image/jpeg,image/*;q=0.9,application/json;q=0.8,*/*;q=0.5",
                "Referer": "https://harvardartmuseums.org/"})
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
            if e.code == 401:
                raise RuntimeError("API anahtarı kabul edilmedi (HTTP 401). Anahtarı doğru "
                                   "kopyaladığından emin ol.")
            if e.code in (429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After", "")
                sure = min(max(int(ra) if ra.isdigit() else bekle, bekle), 300)
                print(f"  ... sunucu yoğun (HTTP {e.code}), {sure} sn bekleniyor "
                      f"({deneme + 1}/{deneme_sayisi})")
                time.sleep(sure)
                bekle = min(bekle * 2, 300)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f"  ... bağlantı hatası ({e}), {bekle} sn bekleniyor")
            time.sleep(bekle)
            bekle = min(bekle * 2, 300)
    raise RuntimeError("Sunucu çok kez hata verdi. Birkaç dakika sonra tekrar çalıştır.")


def kayitlari_topla(anahtar):
    kayitlar = {}
    for q in ARAMALAR:
        sayfa = 1
        while True:
            params = {"apikey": anahtar, "keyword": q, "hasimage": "1", "size": "100",
                      "page": str(sayfa),
                      "fields": "objectid,title,medium,technique,classification,culture,"
                                "dated,creditline,url,primaryimageurl,images"}
            v = json.loads(http_oku(API + "?" + urllib.parse.urlencode(params)).decode("utf-8"))
            time.sleep(BEKLEME)
            bilgi = v.get("info", {})
            for k in v.get("records", []):
                kayitlar.setdefault(k["objectid"], k)
            print(f"  '{q}': sayfa {sayfa}/{bilgi.get('pages', 1)} "
                  f"(toplam {bilgi.get('totalrecords', 0)})")
            if sayfa >= (bilgi.get("pages") or 1):
                break
            sayfa += 1
    return list(kayitlar.values())


def ebrulu_kagit_mi(k):
    if not k.get("primaryimageurl") and not k.get("images"):
        return False
    metin = " ".join(str(k.get(a) or "") for a in
                     ("title", "medium", "technique", "classification")).lower()
    if not any(x in metin for x in ["marbl", "ebru", "abru"]):
        return False
    if not any(x in metin for x in ["paper", "folio", "album", "manuscript", "book"]):
        return False
    return not any(x in metin for x in ELENECEK)


def sinif_tahmin(k):
    metin = " ".join(str(k.get(a) or "") for a in ("title", "medium", "technique")).lower()
    for sinif, kelimeler in ANAHTAR:
        if any(x in metin for x in kelimeler):
            return sinif
    return "belirsiz"


def gorsel_adaylari(k):
    """Denenecek görsel adresleri, sırayla. Biri 403 verirse sonrakine geçilir."""
    adaylar = []
    for g in k.get("images") or []:
        if g.get("iiifbaseuri"):
            b = g["iiifbaseuri"]
            adaylar += [b + f"/full/!{GENISLIK},{GENISLIK}/0/default.jpg",
                        b + "/full/!600,600/0/default.jpg"]
            break
    p = k.get("primaryimageurl")
    if p:
        adaylar += [p + f"?width={GENISLIK}", p]
    adaylar.append(f"https://iiif.harvardartmuseums.org/manifests/object/{k['objectid']}")
    return adaylar


def manifestten_url(manifest_url):
    veri = http_oku(manifest_url)
    m = json.loads(veri.decode("utf-8"))
    svc = m["sequences"][0]["canvases"][0]["images"][0]["resource"]["service"]["@id"]
    return svc + f"/full/!{GENISLIK},{GENISLIK}/0/default.jpg"


ilk_hata_gosterildi = False


def gorsel_indir(k, hedef):
    global ilk_hata_gosterildi
    son_hata = None
    for url in gorsel_adaylari(k):
        try:
            if "/manifests/" in url:
                url = manifestten_url(url)
            http_oku(url, dosyaya=hedef)
            return
        except Exception as e:
            son_hata = e
            if not ilk_hata_gosterildi:
                print(f"    (tanı) {url} -> {e}")
            continue
    ilk_hata_gosterildi = True
    raise son_hata or RuntimeError("görsel adresi yok")


def main():
    p = argparse.ArgumentParser(description="Harvard Art Museums ebru görsellerini indirir.")
    p.add_argument("--cikti", default="ebru_veri")
    p.add_argument("--deneme", action="store_true", help="sadece 5 eserle deneme")
    a = p.parse_args()

    anahtar = os.environ.get("HARVARD_API_KEY", "").strip()
    if not anahtar:
        anahtar = getpass.getpass("Harvard API anahtarını yapıştır (ekranda görünmez), "
                                  "sonra Enter: ").strip()
    if not anahtar:
        raise RuntimeError("API anahtarı girilmedi.")

    for s in SINIFLAR:
        os.makedirs(os.path.join(a.cikti, s), exist_ok=True)

    print("1/2 Harvard koleksiyonunda aranıyor...")
    kayitlar = [k for k in kayitlari_topla(anahtar) if ebrulu_kagit_mi(k)]
    print(f"   {len(kayitlar)} ebrulu kağıt eseri bulundu.")

    print("2/2 Görseller indiriliyor...")
    satirlar, sayac = [], {s: 0 for s in SINIFLAR}
    for n, k in enumerate(kayitlar, 1):
        if a.deneme and len(satirlar) >= 5:
            break
        oid = k["objectid"]
        ad = (f"harvard_{oid}_" + re.sub(r"[^\w\-]+", "_", k.get("title") or "")[:60].strip("_")
              + ".jpg")
        mevcut = [s for s in SINIFLAR if os.path.exists(os.path.join(a.cikti, s, ad))]
        sinif = mevcut[0] if mevcut else sinif_tahmin(k)
        if not mevcut:
            try:
                gorsel_indir(k, os.path.join(a.cikti, sinif, ad))
                time.sleep(BEKLEME)
            except Exception as e:
                print(f"  ! {ad} indirilemedi: {e}")
                continue
        sayac[sinif] += 1
        print(f"  [{n}/{len(kayitlar)}] {sinif:14s} {ad}")
        satirlar.append({"dosya": ad, "on_sinif": sinif, "eser": k.get("title") or "",
                         "kultur": k.get("culture") or "", "tarih": k.get("dated") or "",
                         "teknik": k.get("medium") or "", "kredi": k.get("creditline") or "",
                         "lisans": "Harvard Art Museums - yalnizca ticari olmayan egitim amacli",
                         "kaynak": k.get("url") or ""})

    alanlar = ["dosya", "on_sinif", "eser", "kultur", "tarih", "teknik", "kredi", "lisans", "kaynak"]
    with open(os.path.join(a.cikti, "harvard_lisanslar.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(satirlar)
    with open(os.path.join(a.cikti, "HARVARD_LISANSLAR.md"), "w", encoding="utf-8") as f:
        f.write("## Harvard Art Museums (yalnızca ticari olmayan eğitim amaçlı kullanım)\n\n")
        f.write("Görseller repoda paylaşılmamıştır; yalnızca model eğitiminde kullanılmıştır.\n\n")
        f.write("| Dosya | Eser | Kültür | Tarih | Kredi | Kaynak |\n|---|---|---|---|---|---|\n")
        for s in satirlar:
            t = lambda x: str(x).replace("|", "/")
            f.write(f"| {t(s['dosya'])} | {t(s['eser'])} | {t(s['kultur'])} | {t(s['tarih'])} "
                    f"| {t(s['kredi'])} | {s['kaynak']} |\n")

    print("\nÖn ayrım sonucu (Harvard):")
    for s in SINIFLAR:
        print(f"  {s:14s} {sayac[s]}")
    print("\nBitti. Lisans listesi: harvard_lisanslar.csv ve HARVARD_LISANSLAR.md")
    print("Hatırlatma: Harvard görsellerini GitHub reposuna koyma.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDurduruldu. Tekrar çalıştırırsan kaldığı yerden devam eder.")
        sys.exit(1)
    except RuntimeError as e:
        print(f"\nHATA: {e}")
        sys.exit(1)
