"""Hoparlörden çalınacak drone ses dosyalarını hazırlar (kendi mikrofonumuzla kaydetmek için).

Üç küme birbirinden kaynak düzeyinde ayrıdır:
  egitim       DADS uzun kayıtlarının (B, no 1333-1591) eğitim ayrımı
  kalibrasyon  aynı kaynağın doğrulama ayrımı (egit.py: dogrulama_mi), eğitimde hiç görülmedi
  test         Freesound drone klipleri (training/freesound_indir.py drone --nc-haric), eğitimde yok

Test klipleri modele bakılarak SEÇİLMEZ (yoksa test seti kolaylaşır). TEST_KLIPLERI listesi kayıt
açıklamalarından çıkarıldı; çalınmadan önce kulakla da dinlenir: drone olmayan ya da içinde konuşma geçen klipler --haric ile çıkarılır. DADS'ta da bulunan klipler
(training/sizinti_kontrol.py klasor --yol <VERI>/freesound/drone --havuz dads_drone) yine --haric ile verilir.

Çıktı: VERI_DIZINI/calma/<kume>_<no>.wav (her biri ~2 dk) ve kaynaklar.csv (hangi saniyede hangi klip; atıf için)
Kullanım: python training/calma_hazirla.py [--haric 12345 67890]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from egit import DRONE_KAYNAKLARI, HAZIR, VERI, dogrulama_mi  # noqa: E402
from hazirla import SR, oku  # noqa: E402
from test_seti_olustur import wav_yaz  # noqa: E402

# Freesound'da "drone" etiketi güvenilir değil (buzdolabı, feribot, uzay gemisi efekti de geliyor). Aşağıdakiler
# kayıt sahibinin açıklamasına göre gerçek multikopter uçuşu olan klipler; modele bakılmadan seçildi (15 Aralık).
# Dışarıda bırakılanlar: 524331 (DADS'ta da var: sızıntı), 490856/493678/529055 (pervane uçuş sesi değil),
# 537597/537598 (sabit kanatlı askeri İHA), 428647/428648 (açıklama belirsiz).
TEST_KLIPLERI = {
    "246351", "522673", "387989", "579099", "250086", "332036", "635853", "386702", "470127", "425246", "321687",
    "240116", "578270", "545161", "548296", "365428", "264853", "249408", "263022", "456139", "383904", "569665",
    "257356", "387984", "250084",
}

HEDEF_RMS = 10 ** (-20 / 20)   # klipler arası ses düzeyi eşitlensin
EN_DUSUK_RMS = 10 ** (-45 / 20)  # bundan sessiz parçalar yükseltilince yalnızca gürültü çalar
GECIS = int(0.05 * SR)         # klip başı/sonu 50 ms yumuşatma (tıklama olmasın)


def duzelt(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    x = x * HEDEF_RMS / (np.sqrt(np.mean(x ** 2)) + 1e-9)
    x = x * min(1.0, 0.95 / (np.abs(x).max() + 1e-9))
    rampa = np.linspace(0, 1, GECIS)
    x[:GECIS] *= rampa
    x[-GECIS:] *= rampa[::-1]
    return x


def dads_parcalari(dogrulama: bool, parca_sn: float, rng) -> list[tuple[str, np.ndarray]]:
    """Her uzun DADS kaydından en fazla bir parça: (kaynak adı, sinyal)."""
    ses = np.load(HAZIR / "dads_drone.npy", mmap_mode="r")
    no = np.load(HAZIR / "dads_drone_no.npy")
    lo, hi = DRONE_KAYNAKLARI["B_uzun"]
    n = int(parca_sn * 2)  # 0,5 s'lik parça sayısı
    out = []
    for d in rng.permutation(np.unique(no[(no >= lo) & (no <= hi)])):
        if bool(dogrulama_mi(np.array([d]), "drone")[0]) != dogrulama:
            continue
        idx = np.flatnonzero(no == d)
        if len(idx) < n:
            continue
        bas = int(rng.integers(0, len(idx) - n + 1))
        x = ses[idx[bas:bas + n]].reshape(-1).astype(np.float32) / 32768
        if np.sqrt(np.mean(x ** 2)) >= EN_DUSUK_RMS:
            out.append((f"dads_{d}", x))
    return out


def freesound_parcalari(parca_sn: float, haric: set[str]) -> list[tuple[str, np.ndarray]]:
    liste = VERI / "freesound" / "drone" / "liste.csv"
    if not liste.exists():
        print("freesound/drone yok, test listesi atlandı (training/freesound_indir.py drone --nc-haric)")
        return []
    out = []
    for s in csv.DictReader(open(liste, encoding="utf-8")):
        if s["durum"] != "tamam" or s["id"] not in TEST_KLIPLERI or s["id"] in haric:
            continue
        x = oku(liste.parent / f"{s['id']}.wav")
        n = int(parca_sn * SR)
        if len(x) > n:  # en yüksek enerjili bölüm: klip başındaki sessizlik çalınmasın
            enerji = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
            baslar = np.arange(0, len(x) - n + 1, SR // 2)
            bas = int(baslar[np.argmax(enerji[baslar + n] - enerji[baslar])])
            x = x[bas:bas + n]
        if len(x) >= 3 * SR and np.sqrt(np.mean(x ** 2)) >= EN_DUSUK_RMS:
            out.append((f"freesound_{s['id']} {s['yazar']} {s['lisans']}", x))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parca-sn", type=float, default=12.0)
    ap.add_argument("--dosya-sn", type=float, default=120.0)
    ap.add_argument("--haric", nargs="*", default=[], help="kullanılmayacak Freesound kimlikleri")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    hedef = VERI / "calma"
    hedef.mkdir(parents=True, exist_ok=True)
    for eski in hedef.glob("*.wav"):
        eski.unlink()
    kumeler = {"egitim": (dads_parcalari(False, a.parca_sn, rng), 3),
               "kalibrasyon": (dads_parcalari(True, a.parca_sn, rng), 2),
               "test": (freesound_parcalari(a.parca_sn, set(a.haric)), 3)}
    satirlar = []
    for kume, (parcalar, en_fazla) in kumeler.items():
        no, sure, biriken = 1, 0.0, []
        for k, (ad, x) in enumerate(parcalar):
            satirlar.append({"dosya": f"{kume}_{no}.wav", "saniye": round(sure, 1), "kaynak": ad})
            biriken.append(duzelt(x))
            sure += len(x) / SR
            if sure >= a.dosya_sn or k == len(parcalar) - 1:
                wav_yaz(hedef / f"{kume}_{no}.wav", np.concatenate(biriken))
                print(f"{kume}_{no}.wav: {len(biriken)} klip, {sure:.0f} s")
                no, sure, biriken = no + 1, 0.0, []
                if no > en_fazla:
                    break
    with open(hedef / "kaynaklar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dosya", "saniye", "kaynak"])
        w.writeheader()
        w.writerows(satirlar)
    print(f"Yazıldı: {hedef}")


if __name__ == "__main__":
    main()
