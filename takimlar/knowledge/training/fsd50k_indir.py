"""FSD50K'den (Zenodo 4060432) seçili klipleri arşivin tamamını indirmeden alır.

FSD50K ses arşivleri çok parçalı zip'tir (dev: z01..z05 + zip, eval: z01 + zip). Merkez dizin son
parçadan HTTP Range ile okunur; her klip kendi parçasından tek Range isteğiyle indirilir, CRC-32 ile
doğrulanır, 16 kHz mono PCM16'ya çevrilip yazılır.

Seçim kuralları (zor negatifler):
  * yalnız CC0 1.0 ve CC BY 3.0 lisanslı klipler (NC ve Sampling+ alınmaz)
  * insan sesi etiketleri (konuşma, şarkı, gülme, bağırma, öksürük ...) olan klipler alınmaz
  * başlık, etiket veya açıklamasında drone / quadcopter / UAV / DJI ... geçen klipler alınmaz
  * kalabalık ve sohbet uğultusu (Crowd, Chatter) ayrı işaretlenir; konuşma taraması ayrıca yapılır
  * dev bölümünde kayıtçılar (uploader) eğitim ve kalibrasyona ayrılır; eval bölümü yalnız test içindir
    (FSD50K'de dev ve eval kayıtçıları ortak değildir)

  python training/fsd50k_indir.py --meta FSD50K.metadata.zip --gt FSD50K.ground_truth.zip \
      --hedef <VERI>/fsd --egitim 2400 --kalibrasyon 300 --test 200

Çıktı: <hedef>/<bolum>/<fsd_id>.wav ve <hedef>/liste.csv (id, bölüm, grup, etiketler, lisans,
kayıtçı, başlık, Freesound adresi, süre, SHA-256).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import struct
import time
import urllib.request
import wave
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ZENODO = "https://zenodo.org/records/4060432/files/{}?download=1"
PARCALAR = {"dev": [f"FSD50K.dev_audio.z0{i}" for i in range(1, 6)] + ["FSD50K.dev_audio.zip"],
            "eval": ["FSD50K.eval_audio.z01", "FSD50K.eval_audio.zip"]}
LISANS = {"http://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
          "http://creativecommons.org/licenses/by/3.0/": "CC-BY-3.0"}
INSAN = {"Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
         "Child_speech_and_kid_speaking", "Conversation", "Human_voice", "Singing", "Male_singing",
         "Female_singing", "Laughter", "Giggle", "Chuckle_and_chortle", "Screaming", "Shout", "Yell",
         "Whispering", "Crying_and_sobbing", "Speech_synthesizer", "Breathing", "Cough", "Sneeze", "Gasp",
         "Sigh", "Burping_and_eructation", "Fart", "Respiratory_sounds", "Chewing_and_mastication"}
UGULTU = {"Crowd", "Chatter", "Cheering"}
DRONE = re.compile(r"drone|quad.?copter|quadrocopter|multi.?copter|multirotor|octocopter|hexacopter|\buav\b|"
                   r"\bdji\b|mavic|phantom|\bfpv\b|\brc\b|r/c|radio.?control", re.I)
# Grup -> etiketler. Sırası öncelik: bir klip ilk eşleşen gruba yazılır.
GRUPLAR = {
    "motor_makine": ["Mechanical_fan", "Engine", "Idling", "Accelerating_and_revving_and_vroom", "Engine_starting",
                     "Power_tool", "Drill", "Sawing", "Tools", "Mechanisms", "Printer", "Microwave_oven", "Buzz",
                     "Hiss"],
    "tasit": ["Motorcycle", "Car", "Car_passing_by", "Motor_vehicle_(road)", "Truck", "Bus",
              "Race_car_and_auto_racing", "Traffic_noise_and_roadway_noise", "Vehicle", "Aircraft",
              "Fixed-wing_aircraft_and_airplane", "Boat_and_Water_vehicle", "Train", "Rail_transport",
              "Subway_and_metro_and_underground", "Bicycle", "Skateboard"],
    "doga_hava": ["Insect", "Cricket", "Wind", "Rain", "Raindrop", "Thunder", "Thunderstorm", "Water", "Stream",
                  "Ocean", "Waves_and_surf", "Fire", "Crackle", "Bird", "Bird_vocalization_and_bird_call_and_bird_song",
                  "Chirp_and_tweet", "Crow", "Gull_and_seagull", "Wild_animals", "Frog"],
    "insan_hareket": ["Walk_and_footsteps", "Run", "Applause", "Clapping", "Crowd", "Chatter", "Cheering",
                      "Human_group_actions", "Hands"],
    "ev_gundelik": ["Domestic_sounds_and_home_sounds", "Door", "Knock", "Dishes_and_pots_and_pans",
                    "Cutlery_and_silverware", "Typing", "Computer_keyboard", "Keys_jangling", "Writing",
                    "Toilet_flush", "Water_tap_and_faucet", "Sink_(filling_or_washing)", "Bathtub_(filling_or_washing)",
                    "Frying_(food)", "Boiling", "Pour", "Zipper_(clothing)", "Crumpling_and_crinkling", "Dog",
                    "Bark", "Cat", "Domestic_animals_and_pets"],
    "uyari_muzik": ["Alarm", "Siren", "Vehicle_horn_and_car_horn_and_honking", "Bell", "Church_bell", "Telephone",
                    "Ringtone", "Music", "Musical_instrument"],
}
PAY = {"motor_makine": 0.30, "tasit": 0.25, "doga_hava": 0.15, "insan_hareket": 0.12, "ev_gundelik": 0.10,
       "uyari_muzik": 0.08}


def aralik(url, a, b, deneme=6):
    for i in range(deneme):
        try:
            r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(r, timeout=120) as f:
                veri = f.read()
            if len(veri) == b - a + 1:
                return veri
        except Exception as hata:  # noqa: BLE001
            son = hata
            time.sleep(2 + 3 * i)
    raise RuntimeError(f"{url} {a}-{b}: {son if 'son' in locals() else 'eksik veri'}")


def boyut(url):
    r = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(r, timeout=60) as f:
        return int(f.headers["Content-Range"].split("/")[1])


def merkez_dizin(bolum):
    """{dosya adı: (disk, yerel başlık konumu, sıkıştırılmış boyut, yöntem, crc, açık boyut)}"""
    url = ZENODO.format(PARCALAR[bolum][-1])
    n = boyut(url)
    son = aralik(url, max(0, n - 65536), n - 1)
    i = son.rfind(b"PK\x05\x06")
    _, disk, cd_disk, _, toplam, cd_boy, cd_yer, _ = struct.unpack("<IHHHHIIH", son[i:i + 22])
    j = son.rfind(b"PK\x06\x07")  # ZIP64 bulucu
    if j >= 0:
        _, z64_disk, z64_yer, _ = struct.unpack("<IIQI", son[j:j + 20])
        if z64_disk != len(PARCALAR[bolum]) - 1:
            raise SystemExit("ZIP64 kaydı son parçada değil")
        z64 = aralik(url, z64_yer, z64_yer + 55)
        (_, _, _, _, _, cd_disk, _, toplam, cd_boy, cd_yer) = struct.unpack("<IQHHIIQQQQ", z64[:56])
    if cd_disk != len(PARCALAR[bolum]) - 1:
        raise SystemExit("Merkez dizin son parçada değil")
    cd = aralik(url, cd_yer, cd_yer + cd_boy - 1)
    girdiler, p = {}, 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (_, _, _, _, yontem, _, _, crc, sk, ac, ad_u, ek_u, yorum_u, disk_bas, _, _, yerel) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        ad = cd[p + 46:p + 46 + ad_u].decode("utf-8", "replace")
        ek = cd[p + 46 + ad_u:p + 46 + ad_u + ek_u]
        q = 0
        while q + 4 <= len(ek):
            kimlik, uz = struct.unpack("<HH", ek[q:q + 4])
            if kimlik == 1:  # ZIP64 genişletilmiş alanlar sırayla
                alan, r = ek[q + 4:q + 4 + uz], 0
                if ac == 0xFFFFFFFF:
                    ac = struct.unpack("<Q", alan[r:r + 8])[0]; r += 8
                if sk == 0xFFFFFFFF:
                    sk = struct.unpack("<Q", alan[r:r + 8])[0]; r += 8
                if yerel == 0xFFFFFFFF:
                    yerel = struct.unpack("<Q", alan[r:r + 8])[0]; r += 8
                if disk_bas == 0xFFFF:
                    disk_bas = struct.unpack("<I", alan[r:r + 4])[0]
            q += 4 + uz
        girdiler[ad] = (disk_bas, yerel, sk, yontem, crc, ac)
        p += 46 + ad_u + ek_u + yorum_u
    return girdiler


def parca_oku(bolum, disk, a, n, boyutlar):
    """disk numaralı parçadaki a konumundan n bayt; parça sonunu aşarsa sonraki parçadan devam eder."""
    parcalar = PARCALAR[bolum]
    veri = b""
    while n > 0:
        url = ZENODO.format(parcalar[disk])
        if disk not in boyutlar:
            boyutlar[disk] = boyut(url)
        b = min(a + n, boyutlar[disk]) - 1
        veri += aralik(url, a, b)
        n -= b - a + 1
        disk, a = disk + 1, 0
        if disk >= len(parcalar):
            break
    return veri


def klip_indir(bolum, girdi, boyutlar):
    disk, yerel, sk, yontem, crc, ac = girdi
    # Tek istek: yerel başlık + ad + ek alan + veri. Yerel ek alan merkez dizindekinden uzun olabilir;
    # bu yüzden 1 KB fazla okunur, yetmezse eksik kısım ayrıca istenir.
    ham = parca_oku(bolum, disk, yerel, 30 + 1024 + sk, boyutlar)
    if ham[:4] != b"PK\x03\x04":
        raise RuntimeError("Yerel başlık bulunamadı")
    ad_u, ek_u = struct.unpack("<HH", ham[26:30])
    bas = 30 + ad_u + ek_u
    if bas + sk > len(ham):
        ham += parca_oku(bolum, disk, yerel + len(ham), bas + sk - len(ham), boyutlar)
    ham = ham[bas:bas + sk]
    veri = ham if yontem == 0 else zlib.decompress(ham, -15)
    if zlib.crc32(veri) & 0xFFFFFFFF != crc or len(veri) != ac:
        raise RuntimeError("CRC veya boyut uyuşmuyor")
    with wave.open(io.BytesIO(veri)) as w:
        sr, kanal, gen = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if gen not in (2, 4):
            raise RuntimeError(f"{8 * gen} bit desteklenmiyor")
        x = np.frombuffer(w.readframes(w.getnframes()), {2: "<i2", 4: "<i4"}[gen])
    x = x.reshape(-1, kanal)[:, 0].astype(np.float32) / float(2 ** (8 * gen - 1))
    g = np.gcd(sr, 16000)
    y = resample_poly(x, 16000 // g, sr // g)
    return np.clip(np.round(y * 32767), -32768, 32767).astype("<i2")


def sec(a):
    meta = zipfile.ZipFile(a.meta)
    gt = zipfile.ZipFile(a.gt)
    bilgi = {b: json.load(meta.open(f"FSD50K.metadata/{b}_clips_info_FSD50K.json")) for b in ("dev", "eval")}
    adaylar = []
    for b in ("dev", "eval"):
        for r in csv.DictReader(io.TextIOWrapper(gt.open(f"FSD50K.ground_truth/{b}.csv"), encoding="utf-8")):
            m = bilgi[b][r["fname"]]
            etiket = set(r["labels"].split(","))
            if m["license"] not in LISANS or etiket & INSAN:
                continue
            if DRONE.search(" ".join(str(m.get(k) or "") for k in ("title", "tags", "description"))):
                continue
            grup = next((gr for gr, et in GRUPLAR.items() if etiket & set(et)), None)
            if grup is None:
                continue
            adaylar.append(dict(id=r["fname"], fsd_bolum=b, grup=grup, ugultu=int(bool(etiket & UGULTU)),
                                etiketler=r["labels"], lisans=LISANS[m["license"]], kayitci=m["uploader"],
                                baslik=m["title"], adres=f"https://freesound.org/s/{r['fname']}/"))
    return adaylar


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--hedef", required=True, type=Path)
    ap.add_argument("--egitim", type=int, default=2400)
    ap.add_argument("--kalibrasyon", type=int, default=300)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--en-az-sn", type=float, default=10.0, help="kalibrasyon ve test için en kısa süre")
    ap.add_argument("--tohum", type=int, default=17)
    ap.add_argument("--isci", type=int, default=8)
    a = ap.parse_args()
    rng = random.Random(a.tohum)
    adaylar = sec(a)
    print("Uygun aday:", Counter((c["fsd_bolum"], c["grup"]) for c in adaylar))
    dizinler = {b: merkez_dizin(b) for b in ("dev", "eval")}
    for c in adaylar:
        girdi = dizinler[c["fsd_bolum"]][f"FSD50K.{c['fsd_bolum']}_audio/{c['id']}.wav"]
        c["sure_sn"] = round((girdi[5] - 44) / (2 * 44100), 2)  # FSD50K: 44,1 kHz, 16 bit, tek kanal
        c["girdi"] = girdi
    # dev kayıtçıları: %88 eğitim, %12 kalibrasyon (kayıtçı düzeyinde, sabit tohum)
    kayitcilar = sorted({c["kayitci"] for c in adaylar if c["fsd_bolum"] == "dev"})
    rng.shuffle(kayitcilar)
    kal_k = set(kayitcilar[:max(1, len(kayitcilar) * 12 // 100)])
    for c in adaylar:
        c["bolum"] = "test" if c["fsd_bolum"] == "eval" else ("kalibrasyon" if c["kayitci"] in kal_k else "egitim")
    secilen = []
    for bolum, n in (("egitim", a.egitim), ("kalibrasyon", a.kalibrasyon), ("test", a.test)):
        havuz = [c for c in adaylar if c["bolum"] == bolum and (bolum == "egitim" or c["sure_sn"] >= a.en_az_sn)]
        for grup, pay in PAY.items():
            g = [c for c in havuz if c["grup"] == grup]
            rng.shuffle(g)
            # Bir kayıtçı bir grupta en çok 8 klip versin: tek kişinin sesi baskın olmasın.
            say, al = Counter(), []
            for c in g:
                if say[c["kayitci"]] < 8 and len(al) < round(n * pay):
                    al.append(c); say[c["kayitci"]] += 1
            secilen += al
    print("Seçilen:", Counter((c["bolum"], c["grup"]) for c in secilen))
    boyutlar = {}
    a.hedef.mkdir(parents=True, exist_ok=True)
    liste = a.hedef / "liste.csv"
    yapilmis = {}
    if liste.exists():
        yapilmis = {r["id"]: r for r in csv.DictReader(liste.open(encoding="utf-8"))}

    def indir(c):
        yol = a.hedef / c["bolum"] / f"{c['id']}.wav"
        if c["id"] in yapilmis and yol.exists():
            return yapilmis[c["id"]]
        if yol.exists():
            with wave.open(str(yol)) as w:
                y = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        else:
            y = klip_indir(c["fsd_bolum"], c["girdi"], boyutlar)
            yol.parent.mkdir(parents=True, exist_ok=True)
            gecici = yol.with_suffix(".tmp")
            with wave.open(str(gecici), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                w.writeframes(y.tobytes())
            gecici.replace(yol)
        satir = {k: v for k, v in c.items() if k != "girdi"}
        satir["sure_sn"] = round(len(y) / 16000, 2)
        satir["sha256"] = hashlib.sha256(yol.read_bytes()).hexdigest()
        return satir

    sonuc, hata = [], 0
    with ThreadPoolExecutor(a.isci) as havuz:
        for i, s in enumerate(havuz.map(lambda c: _guvenli(indir, c), secilen)):
            if s is None:
                hata += 1
            else:
                sonuc.append(s)
            if i % 200 == 0:
                print(f"{i}/{len(secilen)} indirildi, hata {hata}", flush=True)
    alanlar = ["id", "bolum", "fsd_bolum", "grup", "ugultu", "etiketler", "lisans", "kayitci", "baslik", "adres",
               "sure_sn", "sha256"]
    with liste.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(sonuc, key=lambda r: (r["bolum"], r["grup"], int(r["id"]))))
    print(f"Bitti: {len(sonuc)} klip, {hata} hata, {liste}")


def _guvenli(f, c):
    try:
        return f(c)
    except Exception as hata:  # noqa: BLE001
        print("HATA", c["id"], hata, flush=True)
        return None


if __name__ == "__main__":
    main()
