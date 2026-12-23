"""DDL (Surrey) saha kayıtlarından seçilmiş parçaları, 12,6 GB'lık zip'in tamamını indirmeden çeker.

Kaynak: Safavi, Safavi, Cook, Wang, "DDL: Dataset and baseline methods for drone detection and localization
using sound", CC BY 4.0, doi:10.5281/zenodo.6459183 (MLSP_2022_Real_Data.zip).
İçerik: 29 ve 31 Mart 2021, dış ortam, 8 kanallı mikrofon dizisi, 96 kHz / 32 bit, 0,1 s'lik ardışık dosyalar.
Drone: DJI Mini 2 (MINI) ve Phantom 4 Pro (PRO4), ~30 m irtifa, 1-249 m yatay menzil (dosya adında).
Gerçek veride drone'suz sınıf yok: tamamı drone.

Yöntem: zip'in merkez dizini HTTP Range ile okunur; her oturumdaki ardışık 0,1 s dosyalar 10 s'lik bloklara
ayrılır, --oran kadarı (eşit aralıklı) seçilir, seçilen bloklar tek Range isteğiyle indirilir. Her blok TEK bir
kanaldan alınır (blok sırasına göre kanal değişir: mikrofon çeşitliliği), 16 kHz mono int16 olarak yazılır.

Çıktı: <hedef>/<oturum>/<oturum>_<YYYYmmddHHMMSS>_<drone>_<ilkno>_r<menzil>_h<irtifa>.wav
Sonra: python training/acik_veri_hazirla.py --ddl <hedef>

  python training/ddl_indir.py <VERI>/../acik/ddl --oran 0.35
"""
from __future__ import annotations

import argparse
import io
import re
import struct
import sys
import time
import urllib.request
import wave
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

URL = "https://zenodo.org/records/6459183/files/MLSP_2022_Real_Data.zip?download=1"
DOSYA_BOYUTU = 307244  # 0,1 s x 8 kanal x 96 kHz x 4 bayt + başlık; 44 baytlık boş dosyalar atlanır
AD = re.compile(r"real_data/([0-9]{6}-T[0-9]{3})/(\d{14})(MINI|PRO4)(\d{3})(\d{3})(\d{3})\d+R.*-(\d{6})\.wav$")


def aralik(a: int, b: int, deneme: int = 6, url: str = URL) -> bytes:
    hata = "eksik veri"
    for i in range(deneme):
        try:
            r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(r, timeout=120) as f:
                d = f.read()
            if len(d) == b - a + 1:
                return d
        except Exception as e:  # ağ hatası: bekle, yeniden dene (429: Zenodo hız sınırı, daha uzun bekle)
            hata = repr(e)
            if "429" in hata:
                time.sleep(30 * (i + 1))
                continue
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"Range {a}-{b} indirilemedi: {hata}")


def merkez_dizin(url: str = URL) -> list[tuple]:
    r = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(r, timeout=60) as f:
        boyut = int(f.headers["Content-Range"].split("/")[1])
    son = aralik(boyut - 200_000, boyut - 1, url=url)
    i = son.rfind(b"PK\x06\x06")
    if i >= 0:
        cd_boyut, cd_ofset = struct.unpack("<QQ", son[i + 40:i + 56])
    else:
        i = son.rfind(b"PK\x05\x06")
        cd_boyut, cd_ofset = struct.unpack("<II", son[i + 12:i + 20])
    cd = aralik(cd_ofset, cd_ofset + cd_boyut - 1, url=url)
    p, girdiler = 0, []
    while cd[p:p + 4] == b"PK\x01\x02":
        yontem, = struct.unpack("<H", cd[p + 10:p + 12])
        csz, usz = struct.unpack("<II", cd[p + 20:p + 28])
        n, e, c = struct.unpack("<HHH", cd[p + 28:p + 34])
        ofset, = struct.unpack("<I", cd[p + 42:p + 46])
        ad = cd[p + 46:p + 46 + n].decode("utf-8", "replace")
        ek = cd[p + 46 + n:p + 46 + n + e]
        q = 0
        while q + 4 <= len(ek):  # zip64 ek alanı
            hid, hl = struct.unpack("<HH", ek[q:q + 4])
            if hid == 1:
                v = list(struct.unpack("<" + "Q" * (hl // 8), ek[q + 4:q + 4 + hl]))
                if usz == 0xFFFFFFFF:
                    usz = v.pop(0)
                if csz == 0xFFFFFFFF:
                    csz = v.pop(0)
                if ofset == 0xFFFFFFFF:
                    ofset = v.pop(0)
            q += 4 + hl
        girdiler.append((ad, usz, csz, ofset, yontem))
        p += 46 + n + e + c
    return girdiler


def girdi_oku(girdi: tuple, url: str = URL) -> bytes:
    """Merkez dizin girdisinin (ad, usz, csz, ofset, yontem) açılmış içeriği."""
    _, _, csz, ofset, yontem = girdi
    h = aralik(ofset, ofset + 30 + 1024 + csz, url=url)
    n, e = struct.unpack("<HH", h[26:30])
    ham = h[30 + n + e:30 + n + e + csz]
    return zlib.decompress(ham, -15) if yontem == 8 else ham


def blok_indir(blok: list[dict], kanal: int, yol: Path):
    bas = min(g["ofset"] for g in blok)
    bit = max(g["ofset"] + 30 + 512 + g["csz"] for g in blok)
    toplam = sum(g["csz"] for g in blok)
    veri = aralik(bas, bit) if bit - bas < 3 * toplam + 1_000_000 else None
    parcalar = []
    for g in sorted(blok, key=lambda g: g["no"]):
        if veri is not None:
            h = veri[g["ofset"] - bas:]
        else:
            h = aralik(g["ofset"], g["ofset"] + 30 + 512 + g["csz"])
        n, e = struct.unpack("<HH", h[26:30])
        ham = h[30 + n + e:30 + n + e + g["csz"]]
        ham = zlib.decompress(ham, -15) if g["yontem"] == 8 else ham
        with wave.open(io.BytesIO(ham)) as w:
            kanallar, genislik, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype={2: "<i2", 4: "<i4"}[genislik])
        parcalar.append(x.reshape(-1, kanallar)[:, kanal % kanallar].astype(np.float32) / (2 ** (8 * genislik - 1)))
    x = resample_poly(np.concatenate(parcalar), 1, sr // 16000)
    tepe = float(np.abs(x).max())
    if tepe > 1.0:
        x = x / tepe
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(".part")
    with wave.open(str(gecici), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16).tobytes())
    gecici.replace(yol)
    return sum(g["csz"] for g in blok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hedef", type=Path)
    ap.add_argument("--oran", type=float, default=0.35, help="oturum başına alınacak blok oranı (1 = hepsi)")
    ap.add_argument("--blok_sn", type=float, default=10.0)
    ap.add_argument("--is", type=int, default=6, dest="is_sayisi")
    ap.add_argument("--kuru", action="store_true")
    a = ap.parse_args()

    print("merkez dizin okunuyor...", flush=True)
    oturumlar = defaultdict(list)
    for ad, usz, csz, ofset, yontem in merkez_dizin():
        m = AD.match(ad)
        if not m or usz != DOSYA_BOYUTU:
            continue
        oturumlar[m.group(1)].append(dict(ad=ad, csz=csz, ofset=ofset, yontem=yontem, zaman=m.group(2),
                                          drone=m.group(3).lower(), menzil=int(m.group(5)),
                                          irtifa=int(m.group(6)), no=int(m.group(7))))
    adet = round(a.blok_sn / 0.1)
    adim = max(1, round(1 / a.oran))
    isler = []
    for oturum, gs in sorted(oturumlar.items()):
        gs.sort(key=lambda g: g["no"])
        kosular, k = [], [gs[0]]
        for g in gs[1:]:
            if g["no"] == k[-1]["no"] + 1:
                k.append(g)
            else:
                kosular.append(k)
                k = [g]
        kosular.append(k)
        bloklar = [k[i:i + adet] for k in kosular for i in range(0, len(k) - adet // 2, adet)]
        bloklar = [b for b in bloklar if len(b) >= adet // 2]
        for j, b in enumerate(bloklar[::adim]):
            menzil = int(np.median([g["menzil"] for g in b]))
            irtifa = int(np.median([g["irtifa"] for g in b]))
            ad = f"{oturum}_{b[0]['zaman']}_{b[0]['drone']}_{b[0]['no']:06d}_r{menzil:03d}_h{irtifa:03d}.wav"
            isler.append((b, j + zlib.crc32(oturum.encode()) % 8, a.hedef / oturum / ad))
    yapilacak = [i for i in isler if not i[2].exists()]
    mb = sum(g["csz"] for b, _, _ in yapilacak for g in b) / 2 ** 20
    print(f"{len(oturumlar)} oturum, {len(isler)} blok seçildi ({len(isler) * a.blok_sn / 60:.0f} dk); "
          f"indirilecek {len(yapilacak)} blok, ~{mb:.0f} MB", flush=True)
    if a.kuru:
        return
    t0, biten, inen = time.time(), 0, 0
    with ThreadPoolExecutor(a.is_sayisi) as h:
        for boyut in h.map(lambda i: blok_indir(*i), yapilacak):
            biten += 1
            inen += boyut
            if biten % 20 == 0 or biten == len(yapilacak):
                hiz = inen / 2 ** 20 / (time.time() - t0)
                print(f"  {biten}/{len(yapilacak)} blok, {inen / 2 ** 20:.0f} MB, {hiz:.1f} MB/s", flush=True)
    print("tamam ->", a.hedef)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
