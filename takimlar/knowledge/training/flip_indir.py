"""16 kanallı DJI Flip veri setinden her kaydın TEK kanalını, 19 GB'lık zip'in tamamını indirmeden çeker.

Kaynak: Wang, Chen, Chen, Liu, "A 16-Channel Acoustic Dataset for Passive Ground-Based Monitoring of Small Drones"
v1.1.0, CC BY 4.0, doi:10.5281/zenodo.23613504.
İçerik: 48 kHz 16 bit, kanal başına ayrı mono WAV (SMD-CR16 çapraz dizi, 42,5 mm aralık).
  - 200 asılı DJI Flip kaydı (~96 s): sessiz dış ortam ve kentsel dış ortam, 5-70 m yatay, 5-30 m yükseklik
  - 28 saha arka planı (kavşak, kampüs trafiği, ağaçta rüzgâr, kapalı alan, ...)
  - 45 hoparlörden yeniden kayıt (FSD50K CC0 kaynaklı): uçak, motosiklet, böcek, fan, matkap, motor, otobüs,
    siren, kalabalık. 'replayed_crowd' (insan sesi/konuşma) ALINMAZ.

Yöntem: zip'in merkez dizini HTTP Range ile okunur; her kayıttan kayıt kimliğine göre seçilen tek kanal (mikrofon
çeşitliliği) indirilir, 16 kHz mono int16 olarak yazılır. Zenodo hız sınırı (429) için az sayıda paralel istek.
Toplam ~2,3 GB indirme, diskte ~0,7 GB.

Çıktı: <hedef>/<recording_id>.wav, <hedef>/recordings.csv (yayıncının üst verisi)
Sonra: python training/acik_veri_hazirla.py --flip <hedef>

  python training/flip_indir.py <VERI>/../acik/flip
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import time
import wave
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ddl_indir import girdi_oku, merkez_dizin  # noqa: E402

URL = ("https://zenodo.org/records/23613504/files/"
       "UAV_Acoustic_Dataset_v1.1.0_Data_and_Experiments_compressed.zip?download=1")
ALINMAZ = {"replayed_crowd"}  # insan sesi


def kanal_sec(kayit_id: str) -> int:
    return zlib.crc32(kayit_id.encode()) % 16


def wav_yaz(ham: bytes, yol: Path):
    with wave.open(io.BytesIO(ham)) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, yol
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    x = resample_poly(x, 1, sr // 16000) if sr != 16000 else x
    tepe = float(np.abs(x).max()) if len(x) else 0.0
    if tepe > 1.0:
        x = x / tepe
    gecici = yol.with_suffix(".part")
    with wave.open(str(gecici), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16).tobytes())
    gecici.replace(yol)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hedef", type=Path)
    ap.add_argument("--is", type=int, default=2, dest="is_sayisi", help="paralel istek (Zenodo 429 verir)")
    ap.add_argument("--kuru", action="store_true")
    a = ap.parse_args()
    a.hedef.mkdir(parents=True, exist_ok=True)

    print("merkez dizin okunuyor...", flush=True)
    girdiler = {g[0]: g for g in merkez_dizin(URL)}
    meta = {}
    for ad in ("recordings.csv", "files.csv"):
        ham = girdi_oku(girdiler[f"dataset/metadata/{ad}"], URL)
        (a.hedef / ad).write_bytes(ham)
        meta[ad] = list(csv.DictReader(io.StringIO(ham.decode("utf-8-sig"))))
    dosyalar = {(f["recording_id"], int(f["channel_index"])): f for f in meta["files.csv"]}

    isler = []
    for r in meta["recordings.csv"]:
        if r["scene_type"] in ALINMAZ:
            continue
        k = r["recording_id"]
        dosya = dosyalar[(k, kanal_sec(k))]
        zip_adi = "dataset/" + dosya["relative_path"]
        isler.append((girdiler[zip_adi], a.hedef / f"{k}.wav", dosya["sha256"]))
    yapilacak = [i for i in isler if not i[1].exists()]
    mb = sum(g[2] for g, _, _ in yapilacak) / 2 ** 20
    print(f"{len(isler)} kayıt seçildi (kayıt başına 1 kanal); indirilecek {len(yapilacak)}, ~{mb:.0f} MB", flush=True)
    if a.kuru:
        return

    def indir(i):
        girdi, yol, beklenen = i
        ham = girdi_oku(girdi, URL)
        if hashlib.sha256(ham).hexdigest() != beklenen:
            raise ValueError(f"Yayıncı SHA-256 özeti uyuşmuyor: {yol.name}")
        wav_yaz(ham, yol)
        return girdi[2]

    t0, biten, inen = time.time(), 0, 0
    with ThreadPoolExecutor(a.is_sayisi) as h:
        for boyut in h.map(indir, yapilacak):
            biten += 1
            inen += boyut
            if biten % 10 == 0 or biten == len(yapilacak):
                print(f"  {biten}/{len(yapilacak)} kayıt, {inen / 2 ** 20:.0f} MB, "
                      f"{inen / 2 ** 20 / (time.time() - t0):.1f} MB/s", flush=True)
    print("tamam ->", a.hedef)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
