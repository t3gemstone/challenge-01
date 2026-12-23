"""Ham veri setlerini eğitime hazır 0.5 s'lik int16 parçalara böler.

Girdi : VERI_DIZINI altındaki dads/, esc50/, musan/, ruzgar_rwth/ (training/veri_indir.sh ile inen)
Çıktı : VERI_DIZINI/hazir/
    dads_drone.npy, dads_drone_no.npy              drone parçaları ve kaynak dosya numaraları
    dads_bos.npy,   dads_bos_no.npy                drone olmayan parçalar ve kaynak dosya numaraları
    esc50.npy, esc50_meta.npz                      ESC-50 parçaları, sınıf/fold/klip bilgisi
    musan.npy, ruzgar.npy                          gürültü havuzu (karıştırma için)
    freesound.npy, freesound_meta.npz              ev aletleri (fön, fan, süpürge, klima): zor negatifler
    kayit.npy, kayit_meta.npz                      kendi kayıtlarımız (oturumlar.csv: egitim + kalibrasyon)

Kullanım: python training/hazirla.py [--isci 2]
          python training/hazirla.py --yalniz-kayitlar     # yeni kayıtlardan sonra (hızlı)
"""
from __future__ import annotations

from izinli import fs_uygun
import argparse
import csv
import io
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ozellik import ORNEKLEME_HIZI as SR, PENCERE_ORNEK as N  # noqa: E402

REPO_KOKU = Path(__file__).resolve().parents[3]
VERI = Path(os.environ.get("VERI_DIZINI", REPO_KOKU.parent / "data"))
HAZIR = VERI / "hazir"
SESSIZ_ESIK = 1e-4  # tepe genliği bunun altındaki parçalar (dijital sessizlik) atılır


def oku(kaynak) -> np.ndarray:
    """Dosya yolu ya da bayt dizisinden 16 kHz mono float32 sinyal."""
    x, sr = sf.read(kaynak, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def parcala(x: np.ndarray) -> list[np.ndarray]:
    """0.5 s'lik örtüşmesiz parçalar; kısa sinyal ortalanıp sıfırla doldurulur, artan kuyruk >= 0.25 s ise
    son N örnek ayrıca alınır. Sessiz parçalar atılır."""
    if len(x) < N:
        y = np.zeros(N, dtype=np.float32)
        bas = (N - len(x)) // 2
        y[bas:bas + len(x)] = x
        adaylar = [y]
    else:
        adaylar = [x[i:i + N] for i in range(0, len(x) - N + 1, N)]
        if len(x) % N >= N // 2:
            adaylar.append(x[-N:])
    return [a for a in adaylar if np.abs(a).max() >= SESSIZ_ESIK]


def int16(parcalar: list[np.ndarray]) -> np.ndarray:
    if not parcalar:
        return np.zeros((0, N), dtype=np.int16)
    a = np.stack(parcalar)
    return np.clip(np.round(a * 32767), -32768, 32767).astype(np.int16)


def dads_parca(yol: str) -> str:
    """Bir DADS parquet dosyasını bellek dostu işler: 64'lük satır grupları halinde okur, her grubu hemen
    int16'ya çevirir (süreç başına ~1 GB'ın altında bellek)."""
    ad = Path(yol).stem.split("-of-")[0]  # train-00012
    hedef = HAZIR / "dads"
    if (hedef / f"{ad}_bos_no.npy").exists():
        return f"{ad}: zaten var"
    sonuc = {"drone": ([], []), "bos": ([], [])}
    for grup in pq.ParquetFile(yol).iter_batches(batch_size=64, columns=["audio"]):
        ses = grup.column(0)
        yollar, baytlar = ses.field("path").to_pylist(), ses.field("bytes")
        for i, dosya in enumerate(yollar):
            tur = "bos" if dosya.startswith("no-drone") else "drone"
            no = int(re.findall(r"\d+", dosya)[0])
            ps = parcala(oku(io.BytesIO(baytlar[i].as_py())))
            if ps:
                sonuc[tur][0].append(int16(ps))
                sonuc[tur][1].extend([no] * len(ps))
        del grup, ses, baytlar
    hedef.mkdir(parents=True, exist_ok=True)
    for tur, (ps, nolar) in sonuc.items():
        x = np.concatenate(ps) if ps else np.zeros((0, N), dtype=np.int16)
        np.save(hedef / f"{ad}_{tur}.npy", x)
        np.save(hedef / f"{ad}_{tur}_no.npy", np.asarray(nolar, dtype=np.int32))
    return f"{ad}: drone {len(sonuc['drone'][1])}, bos {len(sonuc['bos'][1])}"


def dads_birlestir() -> None:
    """Parça dosyalarını tek bir disk dosyasında birleştirir (eğitim mmap ile okur, RAM'e kopyalamaz)."""
    d = HAZIR / "dads"
    parcalar = sorted(p.name[:-len("_bos_no.npy")] for p in d.glob("*_bos_no.npy"))
    for tur in ("drone", "bos"):
        if (HAZIR / f"dads_{tur}_no.npy").exists():
            print(f"dads_{tur}: zaten birleşik")
            continue
        boylar = [np.load(d / f"{p}_{tur}.npy", mmap_mode="r").shape[0] for p in parcalar]
        hedef = np.lib.format.open_memmap(HAZIR / f"dads_{tur}.npy.tmp", mode="w+", dtype=np.int16,
                                          shape=(sum(boylar), N))
        i = 0
        for p, n in zip(parcalar, boylar):
            hedef[i:i + n] = np.load(d / f"{p}_{tur}.npy", mmap_mode="r")
            i += n
        hedef.flush()
        del hedef
        (HAZIR / f"dads_{tur}.npy.tmp").rename(HAZIR / f"dads_{tur}.npy")
        np.save(HAZIR / f"dads_{tur}_no.npy", np.concatenate([np.load(d / f"{p}_{tur}_no.npy") for p in parcalar]))
        print(f"dads_{tur}: {sum(boylar)} parça birleştirildi")
    if len(parcalar) == 39:
        for f in d.glob("*.npy"):
            f.unlink()
        d.rmdir()
        print("ara parça dosyaları silindi")


def esc50() -> None:
    if (HAZIR / "esc50_meta.npz").exists():
        print("esc50: zaten var")
        return
    kok = VERI / "esc50"
    satirlar = list(csv.DictReader(open(kok / "meta" / "esc50.csv")))
    siniflar = sorted({s["category"] for s in satirlar})
    ps, sinif, fold, klip = [], [], [], []
    for k, s in enumerate(satirlar):
        for p in parcala(oku(kok / "audio" / s["filename"])):
            ps.append(p)
            sinif.append(siniflar.index(s["category"]))
            fold.append(int(s["fold"]))
            klip.append(k)
    np.save(HAZIR / "esc50.npy", int16(ps))
    np.savez(HAZIR / "esc50_meta.npz", sinif=np.array(sinif), fold=np.array(fold), klip=np.array(klip),
             sinif_adlari=np.array(siniflar))
    print(f"esc50: {len(ps)} parça, {len(siniflar)} sınıf")


def havuz(ad: str, klasor: Path) -> None:
    if (HAZIR / f"{ad}.npy").exists():
        print(f"{ad}: zaten var")
        return
    ps = []
    for yol in sorted(klasor.rglob("*.wav")):
        ps.extend(parcala(oku(yol)))
    np.save(HAZIR / f"{ad}.npy", int16(ps))
    print(f"{ad}: {len(ps)} parça ({len(ps) * N / SR / 3600:.2f} saat)")


FREESOUND_SINIFLARI = ("fon", "fan", "supurge", "klima")  # training/freesound_indir.py ile inenler
KLIP_BASINA_EN_FAZLA = 120  # 60 s; saatlik tek bir kayıt sınıfı domine etmesin


def freesound() -> None:
    """Zor negatifler (ev aletleri). Klip başına en fazla 120 parça, kayıt boyunca eşit aralıklı seçilir.
    Meta: sinif (FREESOUND_SINIFLARI indeksi), yazar (yazar adının crc32'si; doğrulama ayrımı yazara göre)."""
    import zlib
    if (HAZIR / "freesound_meta.npz").exists():
        print("freesound: zaten var")
        return
    ps, sinif, yazar, klip = [], [], [], []
    for k, ad in enumerate(FREESOUND_SINIFLARI):
        liste = VERI / "freesound" / ad / "liste.csv"
        if not liste.exists():
            print(f"freesound/{ad}: yok, atlandı (training/freesound_indir.py {ad})")
            continue
        n0 = len(ps)
        for s in csv.DictReader(open(liste, encoding="utf-8")):
            if s["durum"] != "tamam" or not fs_uygun(s["lisans"]):
                continue
            p = parcala(oku(VERI / "freesound" / ad / f"{s['id']}.wav"))
            if len(p) > KLIP_BASINA_EN_FAZLA:
                p = [p[i] for i in np.linspace(0, len(p) - 1, KLIP_BASINA_EN_FAZLA).astype(int)]
            ps.extend(p)
            sinif.extend([k] * len(p))
            yazar.extend([zlib.crc32(s["yazar"].encode())] * len(p))
            klip.extend([int(s["id"])] * len(p))
        print(f"freesound/{ad}: {len(ps) - n0} parça ({(len(ps) - n0) * N / SR / 3600:.2f} saat)")
    np.save(HAZIR / "freesound.npy", int16(ps))
    np.savez(HAZIR / "freesound_meta.npz", sinif=np.array(sinif), yazar=np.array(yazar, dtype=np.uint32),
             klip=np.array(klip), sinif_adlari=np.array(FREESOUND_SINIFLARI))


def kayitlar() -> None:
    """Kendi mikrofon kayıtlarımız (training/oturumlar.csv). Yalnızca kullanim=egitim ve kalibrasyon
    oturumları alınır; TEST oturumları buraya asla girmez. Kayıtlar değişebildiği için her seferinde
    yeniden üretilir (küçük). Meta: sinif (sinif_adlari indeksi), pozitif, kalibrasyon (True: doğrulama),
    oturum (oturum_adlari indeksi)."""
    from kayitlar import kayitlari_listele
    secilen = [k for k in kayitlari_listele() if k.kullanim in ("egitim", "kalibrasyon")]
    if not secilen:
        print("kayitlar: egitim/kalibrasyon oturumu yok, atlandı")
        for f in ("kayit.npy", "kayit_meta.npz"):
            (HAZIR / f).unlink(missing_ok=True)
        return
    assert all(k.kullanim != "test" for k in secilen)
    sinif_adlari = sorted({k.sinif for k in secilen})
    oturum_adlari = sorted({f"{k.sinif}/{k.oturum}" for k in secilen})
    ps, sinif, poz, kal, oturum = [], [], [], [], []
    for k in secilen:
        p = parcala(oku(k.yol))
        ps.extend(p)
        sinif.extend([sinif_adlari.index(k.sinif)] * len(p))
        poz.extend([k.pozitif] * len(p))
        kal.extend([k.kullanim == "kalibrasyon"] * len(p))
        oturum.extend([oturum_adlari.index(f"{k.sinif}/{k.oturum}")] * len(p))
    np.save(HAZIR / "kayit.npy", int16(ps))
    np.savez(HAZIR / "kayit_meta.npz", sinif=np.array(sinif), pozitif=np.array(poz), kalibrasyon=np.array(kal),
             oturum=np.array(oturum), sinif_adlari=np.array(sinif_adlari), oturum_adlari=np.array(oturum_adlari))
    kal_np, poz_np = np.array(kal), np.array(poz)
    for ad, m in (("egitim", ~kal_np), ("kalibrasyon", kal_np)):
        print(f"kayitlar/{ad}: drone {int((m & poz_np).sum())}, drone yok {int((m & ~poz_np).sum())} parça")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isci", type=int, default=2, help="DADS için paralel süreç sayısı")
    ap.add_argument("--yalniz-kayitlar", action="store_true", help="yalnızca kendi kayıtlarımızı yeniden hazırla")
    a = ap.parse_args()
    HAZIR.mkdir(parents=True, exist_ok=True)
    print(f"Kaynak: {VERI}\nHedef : {HAZIR}")
    kayitlar()
    if a.yalniz_kayitlar:
        return
    esc50()
    havuz("musan", VERI / "musan" / "noise")
    havuz("ruzgar", VERI / "ruzgar_rwth")
    freesound()
    if all((HAZIR / f"dads_{t}_no.npy").exists() for t in ("drone", "bos")):
        print("dads: zaten birleşik")
        print("Bitti.")
        return
    parcalar = sorted(str(p) for p in (VERI / "dads" / "data").glob("*.parquet"))
    with ProcessPoolExecutor(a.isci) as ex:
        for mesaj in ex.map(dads_parca, parcalar):
            print(mesaj, flush=True)
    dads_birlestir()
    print("Bitti.")


if __name__ == "__main__":
    main()
