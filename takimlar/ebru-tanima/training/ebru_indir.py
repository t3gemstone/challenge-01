#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ebru_indir.py - Wikimedia Commons'tan ebru / ebru kağıdı görsellerini indirir,
türüne göre klasörlere ÖN AYIRIR ve README için lisans listesi yazar.

Ek paket gerekmez (yalnızca Python 3.8+).

Kullanım:
    python ebru_indir.py                 # Commons görsellerini indir
    python ebru_indir.py --deneme        # her kategoriden 3 görsel (hızlı deneme)
    python ebru_indir.py --zenodo        # ayrıca Zenodo battal veri setini indir
    python ebru_indir.py --cikti BASKA_KLASOR

Çıktı (varsayılan "ebru_veri" klasörü):
    ebru_veri/battal, gelgit, tarak, sal, bulbul_yuvasi, cicekli, hatip, belirsiz
    ebru_veri/lisanslar.csv   -> tüm dosyaların yazar/lisans/kaynak listesi
    ebru_veri/LISANSLAR.md    -> README'ye eklenecek hazır tablo

ÖNEMLİ: Klasörlere ayırma dosya adı ve açıklamadaki kelimelere bakan TAHMİNDİR.
Her klasörü elle kontrol et, yanlış olanları doğru klasöre taşı.
İçinde insan yüzü görünen fotoğrafları sil (şartname: kişisel veri olmamalı).
Betiği tekrar çalıştırırsan zaten indirilmiş dosyaları atlar.
"""

import argparse
import csv
import html
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.error
import urllib.request

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = ("EbruEgitimVerisiBetigi/1.1 (https://github.com/t3gemstone/challenge-01; "
              "egitim amacli tek seferlik indirme) python-urllib")
BEKLEME = 2.0          # her görsel indirme arasında saniye (siteye yük bindirmemek için)
BEKLEME_API = 1.0      # her API isteği arasında saniye
GENISLIK = 1024        # görselleri bu genişlikte indir (orijinal çok büyük olabilir)
KATEGORI_SINIRI = 600  # bir kategoriden en fazla bu kadar görsel

# (kategori, varsayılan sınıf, alt kategorilere kaç seviye inilsin).
# Kelime eşleşmesi varsa o kazanır. "Marbled paper" için alt kategorilere
# inilmez; inilirse binlerce Avrupa cilt kapağı gelir.
KATEGORILER = [
    ("Category:Ebru", "belirsiz", 2),
    ("Category:Combed marbled paper", "tarak", 1),
    ("Category:Snail marbled paper", "bulbul_yuvasi", 0),
    ("Category:Spanish wave marbled paper", "belirsiz", 0),   # Avrupa türü, Türk ebrusunda karşılığı yok
    ("Category:Figured marbled paper", "belirsiz", 0),
    ("Category:Veined marbled paper", "belirsiz", 0),
    ("Category:Marbled paper", "belirsiz", 0),
]

# Bu kelimeleri içeren kategoriler atlanır: ebru YAPIM fotoğrafları
# (insan, tekne vb. içerir) ve sınıflandırmaya uygun olmayan içerik.
ATLANACAK_KATEGORI = ["making", "depictions in art", "paste paper", "marbled paintings",
                      " by year", " by decade", " by century", "marbling by ", "bookbinding"]

# Sınıf -> anahtar kelimeler (küçük harf). Sıra önemli: ilk eşleşen kazanır.
ANAHTAR = [
    ("hatip",         ["hatip", "hatib"]),
    ("cicekli",       ["çiçek", "cicek", "flower", "floral", "fleur", "blume", "lale", "tulip",
                       "karanfil", "carnation", "gelincik", "poppy", "papatya", "daisy",
                       "sümbül", "sumbul", "hyacinth", "gül ", "rose", "menekşe", "violet"]),
    ("bulbul_yuvasi", ["bülbül", "bulbul", "nightingale", "snail", "schnecken", "escargot"]),
    ("sal",           ["şal", "shawl", "peacock", "tavus", "bouquet", "pfau"]),
    ("gelgit",        ["gelgit", "gel-git", "gel git", "get-gel", "getgel"]),
    ("tarak",         ["tarak", "combed", "comb marbl", "kamm", "peigne", "nonpareil",
                       "french curl", "dutch marbl"]),
    ("battal",        ["battal", "stone marbl", "stone pattern", "turkish marbl",
                       "türkischmarmor", "türkisch", "turkish paper", "spot marbl",
                       "spotted marbl", "akkase", "taş ebru"]),
]
SINIFLAR = ["battal", "gelgit", "tarak", "sal", "bulbul_yuvasi", "cicekli", "hatip", "belirsiz"]
UZANTILAR = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


def http_oku(url, dosyaya=None, deneme_sayisi=8, veri=None):
    """URL'yi okur. 429 / 5xx hatalarında Retry-After'a uyarak ve giderek
    daha uzun bekleyerek tekrar dener. dosyaya verilirse oraya yazar."""
    bekle = 5
    for deneme in range(deneme_sayisi):
        try:
            req = urllib.request.Request(url, data=veri, headers={"User-Agent": USER_AGENT})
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
            if e.code in (429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After", "")
                sure = int(ra) if ra.isdigit() else bekle
                sure = min(max(sure, bekle), 300)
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
    raise RuntimeError("Sunucu çok kez hata verdi. Birkaç dakika sonra betiği tekrar "
                       "çalıştır, kaldığı yerden devam eder.")


def api_get(params):
    params = dict(params, format="json", maxlag="5")
    govde = urllib.parse.urlencode(params).encode("utf-8")   # POST: uzun istekler sorun olmaz
    for _ in range(5):
        veri = json.loads(http_oku(API, veri=govde).decode("utf-8"))
        if "error" in veri and veri["error"].get("code") == "maxlag":
            print("  ... Commons yoğun (maxlag), 10 sn bekleniyor")
            time.sleep(10)
            continue
        time.sleep(BEKLEME_API)
        return veri
    raise RuntimeError("Commons şu an çok yoğun. Birkaç dakika sonra tekrar dene.")


def kategori_uyeleri(kategori):
    """Bir kategorideki dosyaları ve alt kategorileri döndürür."""
    dosyalar, altlar = [], []
    devam = {}
    while True:
        v = api_get(dict({"action": "query", "list": "categorymembers", "cmtitle": kategori,
                          "cmtype": "file|subcat", "cmlimit": "500"}, **devam))
        for m in v.get("query", {}).get("categorymembers", []):
            (altlar if m["ns"] == 14 else dosyalar).append(m["title"])
        if "continue" in v:
            devam = {"cmcontinue": v["continue"]["cmcontinue"]}
        else:
            return dosyalar, altlar


def dosyalari_topla(sinir=None):
    """{dosya_adi: (varsayilan_sinif, kategori)} sözlüğü döndürür.
    sinir verilirse (deneme) her ana kategoriden en fazla o kadar görsel alır."""
    sonuc, gezilen = {}, set()
    for ana, varsayilan, maks_derinlik in KATEGORILER:
        bu_kategoriden = 0
        kuyruk = [(ana, 0)]
        while kuyruk:
            kat, derinlik = kuyruk.pop(0)
            if kat in gezilen:
                continue
            gezilen.add(kat)
            if any(k in kat.lower() for k in ATLANACAK_KATEGORI):
                print(f"  - atlandı: {kat}")
                continue
            print(f"  kategori: {kat}")
            dosyalar, altlar = kategori_uyeleri(kat)
            for d in dosyalar[:KATEGORI_SINIRI]:
                if sinir and bu_kategoriden >= sinir:
                    break
                if d.lower().endswith(UZANTILAR) and d not in sonuc:
                    sonuc[d] = (varsayilan, kat)
                    bu_kategoriden += 1
            if sinir and bu_kategoriden >= sinir:
                break
            if derinlik < maks_derinlik:
                kuyruk += [(a, derinlik + 1) for a in altlar]
    return sonuc


def html_temizle(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()


def bilgi_al(basliklar):
    """50'şerli gruplar halinde URL, yazar, lisans ve açıklama bilgisini alır."""
    bilgi = {}
    for i in range(0, len(basliklar), 50):
        grup = basliklar[i:i + 50]
        v = api_get({"action": "query", "titles": "|".join(grup), "prop": "imageinfo",
                     "iiprop": "url|extmetadata", "iiurlwidth": str(GENISLIK)})
        for sayfa in v.get("query", {}).get("pages", {}).values():
            ii = (sayfa.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata", {})
            al = lambda k: html_temizle(em.get(k, {}).get("value", ""))
            bilgi[sayfa["title"]] = {
                "indir": ii.get("thumburl") or ii.get("url"),
                "sayfa": ii.get("descriptionurl", ""),
                "yazar": al("Artist") or al("Credit") or "bilinmiyor",
                "lisans": al("LicenseShortName") or "bilinmiyor",
                "lisans_url": al("LicenseUrl"),
                "aciklama": al("ImageDescription")[:300],
                "kategoriler": al("Categories"),
            }
    return bilgi


def sinif_tahmin(baslik, b, varsayilan):
    metin = " ".join([baslik, b.get("aciklama", ""), b.get("kategoriler", "")]).lower()
    for sinif, kelimeler in ANAHTAR:
        if any(k in metin for k in kelimeler):
            return sinif
    return varsayilan


def guvenli_ad(baslik):
    ad = baslik.split(":", 1)[-1]
    ad = re.sub(r'[\\/:*?"<>|]+', "_", ad)
    kok, uz = os.path.splitext(ad)
    uz = ".png" if uz.lower() in (".png",) else ".jpg"  # küçük resimler jpg/png gelir
    return kok[:120] + uz


def indir(url, hedef):
    http_oku(url, dosyaya=hedef)


def commons(cikti, sinir):
    for s in SINIFLAR:
        os.makedirs(os.path.join(cikti, s), exist_ok=True)
    print("1/3 Kategoriler taranıyor...")
    dosyalar = dosyalari_topla(sinir)
    print(f"   {len(dosyalar)} görsel bulundu.")
    print("2/3 Lisans bilgileri alınıyor...")
    bilgi = bilgi_al(list(dosyalar))
    print(f"3/3 Görseller indiriliyor (her biri arası {BEKLEME:.0f} sn bekleme)...")
    satirlar, sayac = [], {s: 0 for s in SINIFLAR}
    for n, (baslik, (varsayilan, kat)) in enumerate(dosyalar.items(), 1):
        b = bilgi.get(baslik)
        if not b or not b["indir"]:
            continue
        sinif = sinif_tahmin(baslik, b, varsayilan)
        ad = guvenli_ad(baslik)
        hedef = os.path.join(cikti, sinif, ad)
        # Daha önce başka klasöre elle taşındıysa tekrar indirme
        mevcut = [s for s in SINIFLAR if os.path.exists(os.path.join(cikti, s, ad))]
        if mevcut:
            sinif = mevcut[0]
        else:
            try:
                indir(b["indir"], hedef)
                time.sleep(BEKLEME)
            except Exception as e:
                print(f"  ! {ad} indirilemedi: {e}")
                continue
        sayac[sinif] += 1
        print(f"  [{n}/{len(dosyalar)}] {sinif:14s} {ad}")
        satirlar.append({"dosya": ad, "on_sinif": sinif, "yazar": b["yazar"],
                         "lisans": b["lisans"], "lisans_url": b["lisans_url"],
                         "kaynak": b["sayfa"], "commons_kategori": kat})
    lisans_yaz(cikti, satirlar)
    print("\nÖn ayrım sonucu:")
    for s in SINIFLAR:
        print(f"  {s:14s} {sayac[s]}")


def lisans_yaz(cikti, satirlar):
    alanlar = ["dosya", "on_sinif", "yazar", "lisans", "lisans_url", "kaynak", "commons_kategori"]
    with open(os.path.join(cikti, "lisanslar.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(satirlar)
    with open(os.path.join(cikti, "LISANSLAR.md"), "w", encoding="utf-8") as f:
        f.write("## Veri seti görsellerinin lisansları\n\n")
        f.write("Görseller Wikimedia Commons'tan alınmıştır; her görselin yazarı ve lisansı aşağıdadır.\n\n")
        f.write("| Dosya | Yazar | Lisans | Kaynak |\n|---|---|---|---|\n")
        for s in satirlar:
            temiz = lambda x: x.replace("|", "/")
            f.write(f"| {temiz(s['dosya'])} | {temiz(s['yazar'])} | {temiz(s['lisans'])} | {s['kaynak']} |\n")
    print(f"\nLisans listesi yazıldı: {os.path.join(cikti, 'lisanslar.csv')} ve LISANSLAR.md")


def zenodo(cikti):
    hedef_klasor = os.path.join(cikti, "zenodo_battal")
    os.makedirs(hedef_klasor, exist_ok=True)
    url = "https://zenodo.org/api/records/17547010"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        kayit = json.loads(r.read().decode("utf-8"))
    for d in kayit.get("files", []):
        ad = d["key"]
        boyut = d.get("size", 0) / 1e6
        hedef = os.path.join(hedef_klasor, ad)
        if os.path.exists(hedef):
            print(f"  zaten var: {ad}")
            continue
        print(f"  indiriliyor: {ad} ({boyut:.0f} MB)")
        indir(d["links"]["self"], hedef)
    with open(os.path.join(hedef_klasor, "KAYNAK.txt"), "w", encoding="utf-8") as f:
        f.write("Turkish Marbling (Ebru) Art, Hatice Ünlerşen, Zenodo, "
                "https://doi.org/10.5281/zenodo.17547010, lisans CC-BY-4.0.\n"
                "Makale: Ünlerşen M.F., Ünlerşen H., Information 2026, "
                "https://doi.org/10.3390/info17010094\n")
    print(f"Zenodo dosyaları: {hedef_klasor} (zip ise çift tıklayıp açabilirsin)")


def main():
    p = argparse.ArgumentParser(description="Ebru eğitim görsellerini Wikimedia Commons'tan indirir.")
    p.add_argument("--cikti", default="ebru_veri", help="çıktı klasörü (varsayılan: ebru_veri)")
    p.add_argument("--deneme", action="store_true", help="her kategoriden 3 görselle hızlı deneme (~20 görsel)")
    p.add_argument("--zenodo", action="store_true", help="Zenodo battal veri setini de indir")
    p.add_argument("--sadece-zenodo", action="store_true", help="yalnızca Zenodo'yu indir")
    a = p.parse_args()
    os.makedirs(a.cikti, exist_ok=True)
    if not a.sadece_zenodo:
        commons(a.cikti, 3 if a.deneme else None)
    if a.zenodo or a.sadece_zenodo:
        print("\nZenodo battal veri seti indiriliyor...")
        zenodo(a.cikti)
    print("\nBitti. Şimdi klasörleri elle kontrol et (bkz. KULLANIM.md).")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDurduruldu. Tekrar çalıştırırsan kaldığı yerden devam eder.")
        sys.exit(1)
    except RuntimeError as e:
        print(f"\nHATA: {e}")
        sys.exit(1)
