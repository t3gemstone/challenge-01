"""Doğrulama ya da test seslerinin eğitim havuzunda (DADS) da bulunup bulunmadığını denetler (veri sızıntısı).

Neden: DADS'ın drone olmayan kısmı ESC-50 kliplerini de içeriyor. ESC-50 fold 5'i doğrulamada kullandığımız
için bu kliplerin bir kısmı eğitime DADS üzerinden girmiş olabilir; o zaman ESC yanlış alarm oranı olduğundan
iyi görünür. Aynı denetim, test seti için seçilen drone kayıtlarının DADS'ta olmadığını göstermek için de
kullanılır.

Yöntem (iki aşama, sıralamadan ve ses düzeyinden etkilenmez):
  1. Aday: her 0,5 s'lik parça için imza: ince çözünürlüklü ortalama log güç spektrumu (257 bant; oda/mikrofon
     rengini taşır, hizalamadan etkilenmez) + log-mel bant ortalaması ve zaman içi standart sapması. Sorgu
     pencereleri 0,25 s kaydırılarak alınır; her biri için havuzda kosinüs benzerliği en yüksek k parça.
     (Yalnız log-mel imzası gürültü benzeri seslerde hedefi ilk 5'e sokamıyordu; spektrum eklenince ilk sırada.)
  2. Doğrulama: aday çiftlerinde dalga biçimi düzeyinde normalize çapraz korelasyon (tüm kaydırmalar). Aynı
     kayıttan gelen parçalar ~0,9+ verir; yalnızca benzer (aynı sınıftan farklı) sesler çok daha düşük kalır.

Kullanım (B bilgisayarında, hazir/ varken):
  python training/sizinti_kontrol.py esc5                 # ESC-50 fold 5 ~ DADS drone yok
  python training/sizinti_kontrol.py esc5 --kaydet        # eşleşen DADS dosyalarını hazir/haric_dads_bos_no.npy'ye yaz
                                                          #  (egit.py bunları otomatik dışarıda bırakır)
  python training/sizinti_kontrol.py klasor --yol <wav_klasoru> --havuz dads_drone   # test adayları ~ DADS drone
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from egit import HAZIR, N  # noqa: E402
from ozellik_torch import LogMel  # noqa: E402

SESSIZ_RMS = 3e-4


def _birim(v: torch.Tensor) -> torch.Tensor:
    v = v - v.mean(dim=1, keepdim=True)
    return v / (v.norm(dim=1, keepdim=True) + 1e-8)


def imza(x16: torch.Tensor, logmel: LogMel, cihaz) -> torch.Tensor:
    """(B, N) int16/float -> (B, 513) birim vektör; sessiz parçalar sıfır vektör."""
    x = x16.to(cihaz).float()
    if x16.dtype == torch.int16:
        x = x / 32768.0
    m = logmel(x)[:, 0]                                                   # (B, 128, 51)
    mel = _birim(torch.cat([m.mean(dim=2), m.std(dim=2)], 1))             # (B, 256)
    pencere = torch.hann_window(512, device=x.device)
    spek = torch.stft(x, 512, 128, 512, pencere, return_complex=True).abs().pow(2).mean(dim=2)
    spek = _birim(torch.log(spek + 1e-10))                                # (B, 257)
    v = _birim(torch.cat([mel, spek], 1))
    sessiz = x.pow(2).mean(dim=1).sqrt() < SESSIZ_RMS
    v[sessiz] = 0
    return v.half()


def havuz_imzalari(x, logmel, cihaz, b=4096):
    parcalar = []
    for i in range(0, len(x), b):
        parcalar.append(imza(torch.from_numpy(np.ascontiguousarray(x[i:i + b])), logmel, cihaz))
        if (i // b) % 10 == 0:
            print(f"\r  havuz imzaları {min(i + b, len(x))}/{len(x)}", end="", flush=True)
    print()
    return torch.cat(parcalar)


def pencerele(sinyal: np.ndarray, adim: int = N // 2) -> np.ndarray:
    if len(sinyal) < N:
        sinyal = np.pad(sinyal, (0, N - len(sinyal)))
    return np.stack([sinyal[i:i + N] for i in range(0, len(sinyal) - N + 1, adim)])


def ncc_toplu(uzun: np.ndarray, kisalar: np.ndarray, cihaz, b: int = 64) -> np.ndarray:
    """ncc_en_yuksek'in GPU'da toplu hali: uzun (L,) ile kisalar (C, N) -> (C,) en iyi korelasyon."""
    u = torch.from_numpy(uzun.astype(np.float32)).to(cihaz)
    n = kisalar.shape[1]
    if len(u) < n:
        u = torch.nn.functional.pad(u, (0, n - len(u)))
    L = len(u)
    boy = 1 << int(np.ceil(np.log2(L + n)))
    U = torch.fft.rfft(u, boy)
    k2 = torch.cat([u.new_zeros(1), torch.cumsum(u.double() ** 2, 0)])
    k1 = torch.cat([u.new_zeros(1, dtype=torch.float64), torch.cumsum(u.double(), 0)])
    toplam = k1[n:] - k1[:-n]
    enerji = ((k2[n:] - k2[:-n]) - toplam ** 2 / n).clamp_min(1e-12).sqrt().float()  # (L-n+1,)
    sonuc = []
    for i in range(0, len(kisalar), b):
        k = torch.from_numpy(kisalar[i:i + b].astype(np.float32)).to(cihaz)
        k = k - k.mean(dim=1, keepdim=True)
        K = torch.fft.rfft(k.flip(1), boy)
        pay = torch.fft.irfft(U[None] * K, boy)[:, n - 1:L]                       # 'valid' kısım
        sonuc.append((pay.abs() / (enerji[None] * (k.norm(dim=1, keepdim=True) + 1e-12))).amax(dim=1).cpu())
    return torch.cat(sonuc).numpy() if sonuc else np.zeros(0)


def ncc_en_yuksek(uzun: np.ndarray, kisa: np.ndarray) -> float:
    """kisa'nın uzun içindeki en iyi hizalanmış normalize çapraz korelasyonu (|.|, 0..1)."""
    uzun = uzun.astype(np.float64)
    kisa = kisa.astype(np.float64) - kisa.mean()
    if len(uzun) < len(kisa):
        uzun = np.pad(uzun, (0, len(kisa) - len(uzun)))
    pay = fftconvolve(uzun, kisa[::-1], mode="valid")
    k2 = np.concatenate([[0.0], np.cumsum(uzun ** 2)])
    k1 = np.concatenate([[0.0], np.cumsum(uzun)])
    n = len(kisa)
    toplam = k1[n:] - k1[:-n]
    enerji = (k2[n:] - k2[:-n]) - toplam ** 2 / n
    payda = np.sqrt(np.maximum(enerji, 1e-12)) * (np.linalg.norm(kisa) + 1e-12)
    return float(np.max(np.abs(pay) / payda))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kip", choices=["esc5", "klasor"])
    ap.add_argument("--yol", type=Path, help="klasor kipinde WAV klasörü (alt klasörler dahil)")
    ap.add_argument("--havuz", default="dads_bos", choices=["dads_bos", "dads_drone"])
    ap.add_argument("--k", type=int, default=32, help="sorgu penceresi başına aday sayısı")
    ap.add_argument("--kosinus", type=float, default=0.9, help="aday için en düşük kosinüs benzerliği")
    ap.add_argument("--ncc", type=float, default=0.8, help="aynı ses kabul eşiği (dalga biçimi korelasyonu)")
    ap.add_argument("--kaydet", action="store_true", help="eşleşen havuz dosya numaralarını hazir/haric_<havuz>_no.npy'ye yaz")
    a = ap.parse_args()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logmel = LogMel().to(cihaz)

    # sorgular: (ad, tam sinyal float32)
    sorgular: list[tuple[str, np.ndarray]] = []
    if a.kip == "esc5":
        esc = np.load(HAZIR / "esc50.npy")
        meta = np.load(HAZIR / "esc50_meta.npz")
        adlar = meta["sinif_adlari"]
        for klip in np.unique(meta["klip"][meta["fold"] == 5]):
            s = meta["klip"] == klip
            sorgular.append((f"esc{klip}:{adlar[meta['sinif'][s][0]]}", esc[s].reshape(-1).astype(np.float32) / 32768))
    else:
        if not a.yol:
            sys.exit("--yol gerekli")
        from hazirla import oku
        for yol in sorted(a.yol.rglob("*.wav")):
            sorgular.append((str(yol.relative_to(a.yol)), oku(yol)))
    print(f"{len(sorgular)} sorgu klibi, havuz {a.havuz}, cihaz {cihaz}")

    havuz = np.load(HAZIR / f"{a.havuz}.npy", mmap_mode="r")
    havuz_no = np.load(HAZIR / f"{a.havuz}_no.npy")
    h_imza = havuz_imzalari(havuz, logmel, cihaz)

    eslesen_klip: dict[str, float] = {}
    eslesen_dosya: set[int] = set()
    en_iyi_ncc = []
    for qi, (ad, sinyal) in enumerate(sorgular):
        q = imza(torch.from_numpy(pencerele(sinyal)), logmel, cihaz)
        benzerlik = (q @ h_imza.T).float()                       # (pencere, havuz)
        deger, idx = benzerlik.topk(a.k, dim=1)
        adaylar = sorted({int(i) for d, i in zip(deger.flatten().tolist(), idx.flatten().tolist()) if d >= a.kosinus})
        en_iyi = 0.0
        if adaylar:
            ncc = ncc_toplu(sinyal, havuz[adaylar].astype(np.float32) / 32768, cihaz)
            en_iyi = float(ncc.max())
            eslesen_dosya.update(int(havuz_no[i]) for i, v in zip(adaylar, ncc) if v >= a.ncc)
        en_iyi_ncc.append(en_iyi)
        if en_iyi >= a.ncc:
            eslesen_klip[ad] = en_iyi
        if qi % 50 == 0:
            print(f"\r  sorgu {qi + 1}/{len(sorgular)}  eşleşen klip {len(eslesen_klip)}", end="", flush=True)
    print()

    en_iyi_ncc = np.array(en_iyi_ncc)
    print(f"\nSONUÇ: {len(sorgular)} sorgu klibinden {len(eslesen_klip)} tanesi havuzda da var "
          f"(%{100 * len(eslesen_klip) / max(len(sorgular), 1):.1f}); eşleşen havuz dosyası: {len(eslesen_dosya)}")
    print("En iyi korelasyon dağılımı (sorgu başına): "
          + ", ".join(f"≥{t}: {int((en_iyi_ncc >= t).sum())}" for t in (0.5, 0.7, 0.8, 0.9, 0.95)))
    for ad, v in sorted(eslesen_klip.items(), key=lambda kv: -kv[1])[:25]:
        print(f"  {ad:<40} ncc {v:.3f}")
    if a.kaydet:
        hedef = HAZIR / f"haric_{a.havuz}_no.npy"
        np.save(hedef, np.array(sorted(eslesen_dosya), dtype=np.int32))
        print(f"Yazıldı: {hedef} ({len(eslesen_dosya)} dosya). egit.py bunları eğitim ve doğrulamadan çıkarır.")


if __name__ == "__main__":
    main()
