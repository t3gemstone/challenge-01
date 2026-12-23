"""Drone / drone-değil sınıflandırıcısını eğitir (EfficientAT MobileNetV3, AudioSet ön eğitimli).

Örnekler:
  # 1) Öğretmen: büyük model (yalnızca eğitimde kullanılır)
  python training/egit.py --model mn40 --adim 6000 --ad ogretmen_mn40
  # 2) Öğrenci: kartta çalışacak küçük model, öğretmenden bilgi damıtma (knowledge distillation)
  python training/egit.py --model mn05 --ogretmen <VERI>/egitim/ogretmen_mn40/en_iyi.pt --ad ogrenci_mn05

Veri  : training/hazirla.py çıktısı (VERI_DIZINI/hazir)
Çıktı : VERI_DIZINI/egitim/<ad>/{en_iyi.pt, son.pt, gunluk.jsonl, ayarlar.json}

Doğrulama iki parçalıdır:
  * DADS doğrulama kümesi: her drone kaynağından ayrı bir pay (bkz. DRONE_KAYNAKLARI); komşu parçalar
    aynı tarafta kalsın diye numara bloklarıyla / uzun kayıtlarda dosya düzeyinde ayrılır. F1, AUC ve
    kaynak bazında yakalama oranı
  * ESC-50 fold 5: eğitimde hiç görülmeyen 50 sınıf çevresel ses -> yanlış alarm oranı (sınıf bazında)
  * Ev aletleri (Freesound fön/fan/süpürge/klima, hazırsa): yazarların ~%20'si doğrulamaya ayrılır ->
    sınıf bazında yanlış alarm oranı. Model seçimi: skor = F1 - ESC yanlış alarm - ev aletleri yanlış alarm
  * Kendi kayıtlarımız (hazırsa, training/oturumlar.csv): kalibrasyon oturumları -> kayit_far (sınıf bazında)
    ve kayit_duyarlilik; skordan ayrıca kayit_far ortalaması ve (1 - kayit_duyarlilik) düşülür.
    Eğitim oturumları negatiflere/karıştırma gürültüsüne (ve drone kayıtları pozitiflere) eklenir.

İnce ayar (kendi kayıtlarımızla, var olan bir modelden):
  python training/egit.py --baslangic <VERI>/egitim/ev_mn05/en_iyi.pt --adim 2000 --lr 1e-4 --isinma 100 --ad kayit_mn05
Sızıntı: hazir/haric_dads_bos_no.npy varsa (training/sizinti_kontrol.py) bu DADS dosyaları kullanılmaz.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from efficientat import get_model  # noqa: E402
from ozellik_torch import LogMel, oz  # noqa: E402

REPO_KOKU = Path(__file__).resolve().parents[3]
VERI = Path(os.environ.get("VERI_DIZINI", REPO_KOKU.parent / "data"))
HAZIR = VERI / "hazir"
N = oz.PENCERE_ORNEK
MODELLER = {  # ad: (genişlik, ağırlık dosyası)
    "mn05": (0.5, "mn05_as_mAP_443.pt"),
    "mn10": (1.0, "mn10_as_mAP_471.pt"),
    "mn20": (2.0, "mn20_as_mAP_478.pt"),
    "mn40": (4.0, "mn40_as_ext_mAP_487.pt"),
}
# DADS drone kaynakları dosya numarasından ayrılır (dosya başına parça sayısı ve klip süresine bakılarak):
#   A: 1-1332 (1 s klipler), B: 1333-1591 (uzun, uzak kayıtlar), C: 1592+ (0.5 s klipler)
# Her kaynağın bir kısmı doğrulamaya ayrılır; B'de ayrım dosya düzeyindedir (aynı kaydın parçaları bölünmez).
DRONE_KAYNAKLARI = {"A_1sn": (1, 1332), "B_uzun": (1333, 1591), "C_05sn": (1592, 10**9)}
# LİSANS: A (1332 adet 1 s klip) Al-Emadi DroneAudioDataset ile birebir aynı sayıda. O veri setinin lisansı (Ekim 2026)
# güvenlik/savunma amaçlı drone tespitini, ticari kullanımı ve yeniden dağıtımı yasaklıyor. Bu yüzden varsayılan
# olarak eğitimde de doğrulamada da KULLANILMAZ (--alemadi_dahil ile açılır; yalnızca karşılaştırma için).
LISANS_HARIC_DRONE = [DRONE_KAYNAKLARI["A_1sn"]]
DOGRULAMA_BLOK = 200  # A ve C'de 200'lük numara blokları; her 10 bloktan biri doğrulama


def dogrulama_mi(no: np.ndarray, tur: str) -> np.ndarray:
    if tur == "drone":
        b_lo, b_hi = DRONE_KAYNAKLARI["B_uzun"]
        uzun = (no >= b_lo) & (no <= b_hi)
        return np.where(uzun, no % 5 == 0, (no // DOGRULAMA_BLOK) % 10 == 0)
    return (no // DOGRULAMA_BLOK) % 10 == 0


def drone_kaynagi(no: np.ndarray) -> np.ndarray:
    k = np.empty(len(no), dtype=object)
    for ad, (lo, hi) in DRONE_KAYNAKLARI.items():
        k[(no >= lo) & (no <= hi)] = ad
    return k


# ----------------------------------------------------------------------------------------------- veri
class Kaynak:
    """Disk üzerindeki (mmap) ya da bellekteki int16 parçalardan rastgele örnek çeker; RAM'e kopyalamaz."""

    def __init__(self, x, idx=None):
        self.x = x
        self.idx = np.arange(len(x)) if idx is None else idx

    def __len__(self):
        return len(self.idx)

    def sec(self, n, rng):
        secilen = np.sort(self.idx[rng.integers(0, len(self.idx), n)])
        return torch.from_numpy(np.ascontiguousarray(self.x[secilen]))

    def hepsi(self):
        return torch.from_numpy(np.ascontiguousarray(self.x[self.idx]))


def dads_yukle(alemadi_dahil: bool = False):
    """DADS'ı mmap ile açar; eğitim/doğrulama ayrımını dosya numarası bloklarına göre yapar."""
    out = {}
    for tur in ("drone", "bos"):
        yol = HAZIR / f"dads_{tur}.npy"
        if not yol.exists():
            raise SystemExit(f"{yol} yok: önce training/hazirla.py çalıştırın")
        x = np.load(yol, mmap_mode="r")
        no = np.load(HAZIR / f"dads_{tur}_no.npy")
        dog = dogrulama_mi(no, tur)
        kullan = np.ones(len(no), dtype=bool)
        haric = HAZIR / f"haric_dads_{tur}_no.npy"  # sizinti_kontrol.py: doğrulama verisiyle aynı ses içeren dosyalar
        if haric.exists():
            kullan = ~np.isin(no, np.load(haric))
            print(f"dads_{tur}: sızıntı listesindeki {int((~kullan).sum())} parça dışarıda bırakıldı")
        if tur == "drone" and not alemadi_dahil:
            lisans = np.zeros(len(no), dtype=bool)
            for lo, hi in LISANS_HARIC_DRONE:
                lisans |= (no >= lo) & (no <= hi)
            kullan &= ~lisans
            print(f"dads_drone: lisans nedeniyle {int(lisans.sum())} parça (Al-Emadi, no 1-1332) dışarıda bırakıldı")
        out[tur] = (Kaynak(x, np.flatnonzero(~dog & kullan)), Kaynak(x, np.flatnonzero(dog & kullan)))
        if tur == "drone":
            out["drone_dog_kaynak"] = drone_kaynagi(no[dog & kullan])
    return out


class Ornekleyici:
    """Her adımda dengeli bir batch kurar: yarısı drone, yarısı drone-değil (kaynaklara oranla).
    Karıştırma gürültüsü de kaynaklardan oranla çekilir."""

    def __init__(self, kaynaklar, negatif_oranlari, gurultu_oranlari, rng, pozitif_oranlari=None):
        self.k, self.oran, self.g_oran, self.rng = kaynaklar, negatif_oranlari, gurultu_oranlari, rng
        self.p_oran = pozitif_oranlari or {"drone": 1.0}

    def _karisik(self, oranlar, n):
        adlar = list(oranlar)
        sayilar = self.rng.multinomial(n, [oranlar[a] for a in adlar])
        return dict(zip(adlar, sayilar))

    def batch(self, b):
        n_drone = b // 2
        parcalar = [self.k[ad].sec(int(n), self.rng) for ad, n in self._karisik(self.p_oran, n_drone).items() if n]
        sayilar = self._karisik(self.oran, b - n_drone)
        n_sentetik = int(sayilar.pop("sentetik_ruzgar", 0))
        parcalar += [self.k[ad].sec(int(n), self.rng) for ad, n in sayilar.items() if n]
        x = torch.cat(parcalar)
        y = torch.cat([torch.ones(n_drone), torch.zeros(b - n_drone)]).long()
        gurultu = torch.cat([self.k[ad].sec(int(n), self.rng)
                             for ad, n in self._karisik(self.g_oran, b).items() if n])
        gurultu = gurultu[torch.from_numpy(self.rng.permutation(b))]
        return x, n_sentetik, y, gurultu


def oranlari_ekle(oranlar: dict, ad: str, pay: float) -> dict:
    """Var olan oranları (1 - pay) ile ölçekleyip yeni kaynağı `pay` oranıyla ekler."""
    return {k: v * (1.0 - pay) for k, v in oranlar.items()} | {ad: pay}


# ------------------------------------------------------------------------------------- veri artırımı
def sentetik_ruzgar(n, cihaz, g):
    """Darbeli (gust) düşük frekanslı gürültü: renkli gürültü x yavaş rastgele zarf."""
    if n == 0:
        return torch.zeros(0, N, device=cihaz)
    beyaz = torch.randn(n, N, device=cihaz, generator=g)
    spek = torch.fft.rfft(beyaz)
    f = torch.fft.rfftfreq(N, 1 / oz.ORNEKLEME_HIZI).to(cihaz)
    kesim = 80 + 400 * torch.rand(n, 1, device=cihaz, generator=g)
    egim = 1.0 + 1.5 * torch.rand(n, 1, device=cihaz, generator=g)
    kazanc = 1.0 / (1.0 + (f[None] / kesim) ** egim)
    x = torch.fft.irfft(spek * kazanc, n=N)
    zarf_kontrol = torch.rand(n, 1, 6, device=cihaz, generator=g)
    zarf = F.interpolate(zarf_kontrol, size=N, mode="linear", align_corners=True)[:, 0]
    x = x * (0.2 + zarf ** 2)
    return x / (x.abs().amax(dim=1, keepdim=True) + 1e-8) * 0.5


def rms(x):
    return x.pow(2).mean(dim=1, keepdim=True).add(1e-10).sqrt()


def ortam_artir(x, g, cihaz, p_yanki=0.35, p_hoparlor=0.25, p_alcak=0.25):
    """Gerçek ortam koşulları (training/kosullar.py'nin toplu torch hali). Sınıftan BAĞIMSIZ uygulanır ki model
    "yankılı/bant sınırlı ses = drone" gibi bir kestirme öğrenmesin. Dayanıklılık analizinde (dayaniklilik.py)
    eski modelin zayıf kaldığı koşullar: telefon hoparlörü + yankı, uzaklık, yankıda artan yanlış alarm.
      yankı    : sentetik oda dürtü yanıtı, RT60 0,15-1,0 s, doğrudan/yansıyan oranı -3..+10 dB
      hoparlör : telefon / küçük hoparlör: alt kesim 100-500 Hz (dik), üst kesim 3,5-8 kHz, hafif doyma
      alçak    : uzaklık / hava sönümü / kalın engel: 1,5-7 kHz alçak geçiren
    """
    b = x.shape[0]
    u = lambda *s: torch.rand(*s, device=cihaz, generator=g)  # noqa: E731
    tepe0 = x.abs().amax(dim=1, keepdim=True) + 1e-8
    # 1) yankı: FFT ile toplu evrişim
    sec = u(b) < p_yanki
    if sec.any():
        n = int(sec.sum())
        L = oz.ORNEKLEME_HIZI  # en uzun 1 s yanıt
        t = torch.arange(L, device=cihaz)[None] / oz.ORNEKLEME_HIZI
        rt60 = 0.15 + 0.85 * u(n, 1)
        kuyruk = torch.randn(n, L, device=cihaz, generator=g) * torch.exp(-6.908 * t / rt60)
        kuyruk[:, : int(0.002 * oz.ORNEKLEME_HIZI)] = 0
        kuyruk = kuyruk / (kuyruk.norm(dim=1, keepdim=True) + 1e-8) * 10 ** (-(-3 + 13 * u(n, 1)) / 20)
        kuyruk[:, 0] = 1.0
        boy = 1 << int(math.ceil(math.log2(N + L)))
        y = torch.fft.irfft(torch.fft.rfft(x[sec], boy) * torch.fft.rfft(kuyruk, boy), boy)[:, :N]
        x = x.clone()
        x[sec] = y
    spek = torch.fft.rfft(x)
    f = torch.fft.rfftfreq(N, 1 / oz.ORNEKLEME_HIZI).to(cihaz)[None]
    kazanc = torch.ones(b, f.shape[1], device=cihaz)
    # 2) hoparlör: 4. derece benzeri dik alt kesim + yumuşak üst kesim
    hop = (u(b) < p_hoparlor).float()[:, None]
    alt = 100 + 400 * u(b, 1)
    ust = 3500 + 4500 * u(b, 1)
    h_kazanc = 1 / torch.sqrt(1 + (alt / (f + 1e-3)) ** 8) / torch.sqrt(1 + (f / ust) ** 4)
    kazanc = kazanc * (hop * h_kazanc + (1 - hop))
    # 3) uzaklık / hava sönümü: alçak geçiren
    alc = (u(b) < p_alcak).float()[:, None]
    kesim = 1500 + 5500 * u(b, 1)
    kazanc = kazanc * (alc / torch.sqrt(1 + (f / kesim) ** 4) + (1 - alc))
    x = torch.fft.irfft(spek * kazanc, n=N)
    # hoparlör doyması (küçük hoparlörün yüksek seste bozulması)
    surme = (1 + 3 * u(b, 1)) * hop
    tepe = x.abs().amax(dim=1, keepdim=True) + 1e-8
    x = torch.where(surme > 0, torch.tanh((1 + surme) * x / tepe) / torch.tanh(1 + surme) * tepe, x)
    return x / (x.abs().amax(dim=1, keepdim=True) + 1e-8) * tepe0


def artir(x, y, gurultu, g, cihaz, ortam=False, mikrofon=False, snr_alt=None):
    """x, gurultu: (B, N) float [-1,1] GPU'da. ortam=False: ev_mn05 ile birebir aynı (varsayılan) tarif.
    ortam=True (deneysel, --ortam): + yankı/hoparlör/uzaklık, drone SNR alt sınırı -8 dB, düzey -40 dBFS'e kadar.
    15 Ara mini A/B (tek DADS parçası + ESC-50, 1500 adım): drone yakalamada fark ölçülemedi, yanlış alarm
    arttı (temiz %0,5 -> %2,5; telefon hoparlörü %3,8 -> %8,8). Bu yüzden varsayılan DEĞİL; tam veride ve kendi
    kalibrasyon kayıtlarımızda karşılaştırılmadan kullanılmamalı."""
    b = x.shape[0]
    u = lambda *s: torch.rand(*s, device=cihaz, generator=g)  # noqa: E731
    # 1) gürültü karıştırma: drone için daha sık ve düşük SNR
    p_karistir = torch.where(y == 1, 0.8, 0.4).to(cihaz)
    karistir = (u(b) < p_karistir).float()[:, None]
    if snr_alt is None:
        snr_alt = -8.0 if ortam else -5.0
    snr_db = torch.where(y[:, None] == 1, snr_alt + (20 - snr_alt) * u(b, 1), 0 + 20 * u(b, 1))
    olcek = rms(x) / (rms(gurultu) * 10 ** (snr_db / 20))
    x = x + karistir * olcek * gurultu
    # 1b) oda yankısı, hoparlör, uzaklık (karışımın tamamına: iki kaynak da aynı odada)
    if ortam:
        x = ortam_artir(x, g, cihaz)
    # 2) rastgele mikrofon / oda tınısı: frekans ekseninde yumuşak rastgele eğri (+ alçak frekans kesimi)
    eq = (u(b) < (0.8 if mikrofon else 0.6)).float()[:, None]
    spek = torch.fft.rfft(x)
    f = torch.fft.rfftfreq(N, 1 / oz.ORNEKLEME_HIZI).to(cihaz)[None]
    if mikrofon:
        # --mikrofon: gerçek mikrofon tepkileri kadar geniş (Reuter vd. 2026, arXiv 2605.31329: dış veride en
        # büyük kazanç). Logaritmik frekansta 12 nokta, +-8 dB; eğim (tilt) +-6 dB/dekad; %35 alçak geçiren 3,5-8 kHz.
        log_f = torch.log10(f.clamp(min=20.0))
        kontrol = 16 * (u(b, 1, 12) - 0.5)
        konum = (log_f - log_f.min()) / (log_f.max() - log_f.min())  # 0..1
        idx = (konum * 11).clamp(0, 11 - 1e-6)
        alt = idx.floor().long().expand(b, -1)
        oran = (idx - idx.floor()).expand(b, -1)
        k = kontrol[:, 0]
        egri_db = torch.gather(k, 1, alt) * (1 - oran) + torch.gather(k, 1, alt + 1) * oran
        egri_db = egri_db + (12 * (u(b, 1) - 0.5)) * (log_f - 3.0)  # 1 kHz etrafında eğim
        alt_kesim = 30 + 370 * u(b, 1)
        ust = torch.where(u(b, 1) < 0.35, 3500 + 4500 * u(b, 1), torch.full((b, 1), 1e6, device=cihaz))
        alcak_geciren = 1.0 / torch.sqrt(1 + (f / ust) ** 8)
    else:
        kontrol = 6 * (u(b, 1, 8) - 0.5)  # +-3 dB, 8 nokta
        egri_db = F.interpolate(kontrol, size=f.shape[1], mode="linear", align_corners=True)[:, 0]
        alt_kesim = 30 + 200 * u(b, 1)
        alcak_geciren = 1.0
    yuksek_geciren = 1.0 / torch.sqrt(1 + (alt_kesim / (f + 1e-3)) ** 4)
    kazanc = (10 ** (egri_db / 20)) * yuksek_geciren * alcak_geciren
    x = eq * torch.fft.irfft(spek * kazanc, n=N) + (1 - eq) * x
    # 3) zaman kaydırma ve genel ses düzeyi
    kaydir = torch.randint(0, N, (b,), device=cihaz, generator=g)
    idx = (torch.arange(N, device=cihaz)[None] + kaydir[:, None]) % N
    x = torch.gather(x, 1, idx)
    en_dusuk = -40.0 if ortam else -30.0  # dBFS tepe
    hedef_tepe = 10 ** ((en_dusuk + (-3 - en_dusuk) * u(b, 1)) / 20)
    x = x / (x.abs().amax(dim=1, keepdim=True) + 1e-8) * hedef_tepe
    return x


def frekans_kaydirmali_logmel(logmel, x, g, cihaz, oran, p=0.5):
    """LogMel ile aynı öznitelik, ama örneklerin `p` kadarında STFT güç spektrumunun frekans ekseni rastgele
    r oranıyla ölçeklenir (r, [1/(1+oran), 1+oran] aralığında log-düzgün; süre değişmez). Farklı drone'ların
    farklı pervane devrini (harmoniklerin yerini) ve Doppler kaymasını taklit eder. İki sınıfa eşit uygulanır."""
    b = x.shape[0]
    log_r = (torch.rand(b, device=cihaz, generator=g) * 2 - 1) * math.log1p(oran)
    r = torch.where(torch.rand(b, device=cihaz, generator=g) < p, torch.exp(log_r), torch.ones_like(log_r))
    x = torch.cat([x[:, :1], x[:, 1:] - oz.ON_VURGU * x[:, :-1]], dim=1)
    spek = torch.stft(x, n_fft=oz.N_FFT, hop_length=oz.ADIM, win_length=oz.PENCERE_BOYU,
                      window=logmel.pencere, center=True, pad_mode="reflect", return_complex=True)
    guc = spek.real ** 2 + spek.imag ** 2                                     # (B, F, T)
    nf, nt = guc.shape[1], guc.shape[2]
    k = (torch.arange(nf, device=cihaz, dtype=torch.float32)[None] / r[:, None]).clamp(max=nf - 1)
    k0 = k.floor().long()
    k1 = (k0 + 1).clamp(max=nf - 1)
    w = (k - k0)[:, :, None]
    guc = ((1 - w) * guc.gather(1, k0[:, :, None].expand(-1, -1, nt))
           + w * guc.gather(1, k1[:, :, None].expand(-1, -1, nt))) / r[:, None, None]  # toplam enerji korunur
    mel = torch.matmul(logmel.mel, guc)
    return ((torch.log(mel + 1e-5) + 4.5) / 5.0).unsqueeze(1)


def spec_augment(m, g, cihaz):
    b, _, nf, nt = m.shape
    for _ in range(2):
        w = torch.randint(0, 17, (b,), device=cihaz, generator=g)
        s = (torch.rand(b, device=cihaz, generator=g) * (nf - w)).long()
        ar = torch.arange(nf, device=cihaz)[None]
        maske = (ar >= s[:, None]) & (ar < (s + w)[:, None])
        m = m.masked_fill(maske[:, None, :, None], 0.0)
    w = torch.randint(0, 9, (b,), device=cihaz, generator=g)
    s = (torch.rand(b, device=cihaz, generator=g) * (nt - w)).long()
    ar = torch.arange(nt, device=cihaz)[None]
    maske = (ar >= s[:, None]) & (ar < (s + w)[:, None])
    return m.masked_fill(maske[:, None, None, :], 0.0)


# ------------------------------------------------------------------------------------------- model
def model_kur(ad, n_sinif=2):
    genislik, agirlik = MODELLER[ad]
    m = get_model(num_classes=n_sinif, pretrained_name=None, width_mult=genislik)
    sd = torch.load(VERI / "agirliklar" / agirlik, map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.startswith("classifier.5.")}  # 527 sınıflık son katman
    eksik, _ = m.load_state_dict(sd, strict=False)
    assert all(k.startswith("classifier.5.") for k in eksik), eksik
    return m


@torch.no_grad()
def tahmin(model, logmel, x_int16, cihaz, b=256):
    model.eval()
    olasiliklar = []
    for i in range(0, len(x_int16), b):
        x = x_int16[i:i + b].to(cihaz, non_blocking=True).float() / 32768.0
        with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz.type == "cuda"):
            logit, _ = model(logmel(x))
        olasiliklar.append(torch.softmax(logit.float(), dim=1)[:, 1].cpu())
    model.train()
    return torch.cat(olasiliklar).numpy()


def degerlendir(model, logmel, dog, esc_sinif_adlari, cihaz, esik=0.5):
    p_drone = tahmin(model, logmel, dog["drone"], cihaz)
    p_bos = tahmin(model, logmel, dog["bos"], cihaz)
    p_esc = tahmin(model, logmel, dog["esc"], cihaz) if "esc" in dog else None
    ev = {}
    if "ev" in dog:  # ev aletleri (Freesound, doğrulamaya ayrılan yazarlar): sınıf bazında yanlış alarm
        p_ev = tahmin(model, logmel, dog["ev"], cihaz)
        ev = {str(ad): float((p_ev[dog["ev_sinif"] == k] >= esik).mean())
              for k, ad in enumerate(dog["ev_sinif_adlari"]) if (dog["ev_sinif"] == k).any()}
        ev["ortalama"] = float(np.mean(list(ev.values())))
    kayit, kayit_kaynak = {}, {}
    if "kayit" in dog:  # kendi kalibrasyon kayıtlarımız: sınıf bazında alarm oranı (drone için yakalama)
        p_k = tahmin(model, logmel, dog["kayit"], cihaz)
        for k, ad in enumerate(dog["kayit_sinif_adlari"]):
            s = dog["kayit_sinif"] == k
            # kaynak başına eşit: saatlerce süren yakın Kielce kaydı, birkaç dakikalık uzak ITU kaydını bastırmasın
            oran = {str(kk): float((p_k[s & (dog["kayit_kaynak"] == kk)] >= esik).mean())
                    for kk in np.unique(dog["kayit_kaynak"][s])}
            if oran:
                kayit[str(ad)] = float(np.mean(list(oran.values())))
                kayit_kaynak[str(ad)] = oran
    y = np.r_[np.ones(len(p_drone)), np.zeros(len(p_bos))]
    p = np.r_[p_drone, p_bos]
    tp = (p_drone >= esik).sum()
    fp = (p_bos >= esik).sum()
    fn = (p_drone < esik).sum()
    hassasiyet = tp / max(tp + fp, 1)
    duyarlilik = tp / max(tp + fn, 1)
    f1 = 2 * hassasiyet * duyarlilik / max(hassasiyet + duyarlilik, 1e-9)

    kaynak_duyarlilik = {str(k): float((p_drone[dog["drone_kaynak"] == k] >= esik).mean())
                         for k in np.unique(dog["drone_kaynak"])}
    if p_esc is None:
        far = float((p_bos >= esik).mean())
        return {"f1": float(f1), "hassasiyet": float(hassasiyet), "duyarlilik": float(duyarlilik),
                "auc": float(roc_auc_score(y, p)), "kalibrasyon_far": far,
                "kaynak_duyarlilik": kaynak_duyarlilik, "skor": float(f1 - far)}
    esc_far = float((p_esc >= esik).mean())
    sinif_far = {}
    for k, ad in enumerate(esc_sinif_adlari):
        s = dog["esc_sinif"] == k
        if s.any():
            sinif_far[str(ad)] = float((p_esc[s] >= esik).mean())
    en_kotu = dict(sorted(sinif_far.items(), key=lambda kv: -kv[1])[:6])
    kayit_far = [v for k, v in kayit.items() if k != "drone"]
    kayit_ozet = {"kayit_alarm": kayit, "kayit_alarm_kaynak": kayit_kaynak,
                  "kayit_far": float(np.mean(kayit_far)) if kayit_far else 0.0,
                  "kayit_duyarlilik": kayit.get("drone", 1.0)}
    return kayit_ozet | {
        "f1": float(f1), "hassasiyet": float(hassasiyet), "duyarlilik": float(duyarlilik),
        "auc": float(roc_auc_score(y, p)), "dads_far": float((p_bos >= esik).mean()),
        "esc_far": esc_far, "esc_en_kotu": en_kotu, "ev_far": ev, "kaynak_duyarlilik": kaynak_duyarlilik,
        # seçim ölçütü: drone yakalama (F1) ve görülmemiş seslerde yanlış alarmın birlikte iyi olması
        "skor": float(f1 - esc_far - ev.get("ortalama", 0.0)
                      - kayit_ozet["kayit_far"] - (1.0 - kayit_ozet["kayit_duyarlilik"])),
    }


# -------------------------------------------------------------------------------------------- ana
def eski_havuz(a):
    # veri (DADS diskten mmap ile okunur; yalnızca küçük kaynaklar ve doğrulama kümesi RAM'e alınır)
    dads = dads_yukle(a.alemadi_dahil)
    esc = np.load(HAZIR / "esc50.npy")
    meta = np.load(HAZIR / "esc50_meta.npz")
    esc_egit = meta["fold"] != 5
    kaynaklar = {
        "drone": dads["drone"][0], "dads_bos": dads["bos"][0],
        "esc50": Kaynak(esc[esc_egit]), "musan": Kaynak(np.load(HAZIR / "musan.npy")),
        "ruzgar": Kaynak(np.load(HAZIR / "ruzgar.npy")),
    }
    dog = {"drone": dads["drone"][1].hepsi(), "bos": dads["bos"][1].hepsi(),
           "drone_kaynak": dads["drone_dog_kaynak"],
           "esc": torch.from_numpy(esc[~esc_egit]), "esc_sinif": meta["sinif"][~esc_egit]}
    negatif_oranlari = {"dads_bos": 0.50, "esc50": 0.22, "musan": 0.15, "ruzgar": 0.06, "sentetik_ruzgar": 0.07}
    gurultu_oranlari = {"musan": 0.35, "esc50": 0.30, "dads_bos": 0.25, "ruzgar": 0.10}
    if (HAZIR / "freesound.npy").exists() and not a.ev_yok:
        # ev aletleri (fön, fan, süpürge, klima): zor negatif + karıştırma gürültüsü.
        # Doğrulama ayrımı yazara göre (~%20): aynı cihaz/kişi hem eğitimde hem doğrulamada olmaz.
        fs = np.load(HAZIR / "freesound.npy")
        fs_meta = np.load(HAZIR / "freesound_meta.npz")
        fs_dog = fs_meta["yazar"] % 5 == 0
        # ESC-50 de Freesound'dan derlendi: fold 5 ile aynı kayıttan (src_file = Freesound kimliği) gelen klipler eğitime girmez
        with open(VERI / "esc50" / "meta" / "esc50.csv", encoding="utf-8") as f:
            esc5_kimlik = [int(s["src_file"]) for s in csv.DictReader(f) if s["fold"] == "5"]
        fs_sizinti = np.isin(fs_meta["klip"], esc5_kimlik) & ~fs_dog
        print(f"freesound: ESC-50 fold 5 ile ortak {int(fs_sizinti.sum())} parça eğitimden çıkarıldı")
        kaynaklar["ev"] = Kaynak(fs[~fs_dog & ~fs_sizinti])
        dog |= {"ev": torch.from_numpy(fs[fs_dog]), "ev_sinif": fs_meta["sinif"][fs_dog],
                "ev_sinif_adlari": fs_meta["sinif_adlari"]}
        negatif_oranlari = {"dads_bos": 0.40, "esc50": 0.18, "ev": 0.20, "musan": 0.12, "ruzgar": 0.05,
                            "sentetik_ruzgar": 0.05}
        gurultu_oranlari = {"musan": 0.30, "esc50": 0.25, "dads_bos": 0.20, "ev": 0.15, "ruzgar": 0.10}
    pozitif_oranlari = {"drone": 1.0}
    if (HAZIR / "kayit_meta.npz").exists() and not a.kayit_yok:
        # Kendi mikrofonumuzla kayıtlar (oturumlar.csv). TEST oturumları hazirla.py'de hiç alınmaz.
        kx = np.load(HAZIR / "kayit.npy")
        km = np.load(HAZIR / "kayit_meta.npz")
        kal, poz = km["kalibrasyon"], km["pozitif"]
        # Kaynak (veri seti) başına eşit pay: oturum adının '-' öncesi (itu-e -> itu, kie-d03-h5y0 -> kie;
        # kendi oturumlarımız a1oda -> a1oda). Böylece 11 saatlik Kielce 26 dakikalık ITU'yu (uzak drone) bastırmaz.
        oturum_kaynak = np.array([o.split("/", 1)[1].split("-")[0] for o in km["oturum_adlari"]])[km["oturum"]]
        for poz_mu, onek, pay in ((False, "kayit", a.kayit_orani), (True, "kayit_drone", a.kayit_drone_orani)):
            secim = ~kal & (poz == poz_mu)
            adlar = sorted(set(oturum_kaynak[secim]))
            if not adlar:
                continue
            yeni = {f"{onek}_{ad}": pay / len(adlar) for ad in adlar}
            for ad in adlar:
                kaynaklar[f"{onek}_{ad}"] = Kaynak(kx, np.flatnonzero(secim & (oturum_kaynak == ad)))
            if poz_mu:
                pozitif_oranlari = {"drone": 1.0 - pay} | yeni
            else:
                negatif_oranlari = {k: v * (1.0 - pay) for k, v in negatif_oranlari.items()} | yeni
                gurultu_oranlari = {k: v * (1.0 - pay) for k, v in gurultu_oranlari.items()} | yeni
        if kal.any():
            dog |= {"kayit": torch.from_numpy(kx[kal]), "kayit_sinif": km["sinif"][kal],
                    "kayit_kaynak": oturum_kaynak[kal],
                    "kayit_sinif_adlari": km["sinif_adlari"]}
    return kaynaklar, dog, pozitif_oranlari, negatif_oranlari, gurultu_oranlari, meta


def izinli_havuz(dizin, ek_negatif=(), karistir=()):
    """ek_negatif: [(ek_negatif.py paket dizini, pay)]. Yalnız eğitim negatifi ve karıştırma gürültüsü
    olarak girer; kalibrasyon (ağırlık ve eşik seçimi) yalnız izinli paketten gelir."""
    from izinli import yukle
    x, kal, poz, kaynak, _, veri_id = yukle(dizin)
    kaynaklar, dog = {}, {"drone_kaynak": kaynak[kal & poz]}
    oranlar = []
    for etiket, ad in ((True, "drone"), (False, "bos")):
        egitim = ~kal & (poz == etiket)
        dog[ad] = torch.from_numpy(x[kal & (poz == etiket)])
        adlar = np.unique(kaynak[egitim])
        if not len(adlar) or not len(dog[ad]):
            raise SystemExit(f"Eksik eğitim veya kalibrasyon sınıfı: {ad}")
        oranlar.append({f"{ad}_{k}": 1 / len(adlar) for k in adlar})
        for k in adlar:
            kaynaklar[f"{ad}_{k}"] = Kaynak(x, np.flatnonzero(egitim & (kaynak == k)))
    if ek_negatif:
        from ek_negatif import yukle as ek_yukle
        kimlikler = [veri_id]
        for yol, pay in ek_negatif:
            ex, ad, kimlik = ek_yukle(yol)
            kaynaklar[f"bos_{ad}"] = Kaynak(ex)
            oranlar[1] = oranlari_ekle(oranlar[1], f"bos_{ad}", pay)
            kimlikler.append(kimlik)
        veri_id = hashlib.sha256("|".join(kimlikler).encode()).hexdigest()
    # --karistir: yalnız drone ve negatiflerin üstüne bindirilen gürültü havuzuna girer (sınıf örneği olmaz).
    # Aynı paket --ek_negatif ile de verildiyse var olan kaynak kullanılır.
    gurultu = dict(oranlar[1])
    if karistir:
        from ek_negatif import yukle as ek_yukle
        kimlikler = [veri_id]
        for yol, pay in karistir:
            ex, ad, kimlik = ek_yukle(yol)
            anahtar = f"bos_{ad}" if f"bos_{ad}" in kaynaklar else f"gur_{ad}"
            kaynaklar.setdefault(anahtar, Kaynak(ex))
            gurultu = oranlari_ekle({k: v for k, v in gurultu.items() if k != anahtar}, anahtar, pay)
            kimlikler.append("karistir:" + kimlik)
        veri_id = hashlib.sha256("|".join(kimlikler).encode()).hexdigest()
    return kaynaklar, dog, *oranlar, gurultu, veri_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELLER), default="mn05")
    ap.add_argument("--ad", default=None, help="çıktı klasörü adı")
    ap.add_argument("--adim", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--isinma", type=int, default=500)
    ap.add_argument("--dogrula_her", type=int, default=1000)
    ap.add_argument("--ogretmen", default=None, help="damıtma için öğretmen kontrol noktası (.pt)")
    ap.add_argument("--kd_agirlik", type=float, default=0.5)
    ap.add_argument("--kd_sicaklik", type=float, default=2.0)
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--ev_yok", action="store_true", help="Freesound ev aletleri verisini kullanma (eski davranış)")
    ap.add_argument("--kayit_yok", action="store_true", help="kendi kayıtlarımızı (hazir/kayit.npy) kullanma")
    ap.add_argument("--alemadi_dahil", action="store_true",
                    help="DADS'taki Al-Emadi kliplerini (no 1-1332) kullan; lisansı izin vermiyor, yalnızca karşılaştırma")
    ap.add_argument("--mikrofon", action="store_true",
                    help="geniş mikrofon tepkisi artırması (+-8 dB, eğim, alçak geçiren); dış veride genelleme için")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="ağırlıkların üstel ortalaması (ör. 0.999): doğrulanan ve kaydedilen model ortalama olur; "
                         "SWA benzeri, dış veride genelleme için. 0 = kapalı")
    ap.add_argument("--ortam", action="store_true",
                    help="DENEYSEL: yankı / hoparlör / uzaklık artırması (bkz. artir(); varsayılan kapalı = ev_mn05 tarifi)")
    ap.add_argument("--frekans_kaydir", type=float, default=0.0, metavar="ORAN",
                    help="örneklerin yarısında spektrumu [1/(1+ORAN), 1+ORAN] oranıyla frekansta ölçekle (ör. 0.15); 0 kapalı")
    ap.add_argument("--baslangic", default=None, help="ince ayar: ağırlıkları bu kontrol noktasından başlat (.pt)")
    ap.add_argument("--kayit_orani", type=float, default=0.15, help="negatiflerde ve gürültüde kendi kayıtlarımızın payı")
    ap.add_argument("--kayit_drone_orani", type=float, default=0.2, help="pozitiflerde kayıt (kendi + açık veri, kaynak başına eşit) drone payı; açık verilerle 0.5 önerilir")
    ap.add_argument("--izinli", help="izinli.py paket dizini. Yalnız bu kayıtlardan eğitim ve doğrulama")
    ap.add_argument("--ek_negatif", action="append", default=[], metavar="DIZIN:PAY",
                    help="--izinli ile: ek_negatif.py paketi ve negatiflerdeki payı (ör. ek-musan:0.25). "
                         "Yalnız eğitimde negatif ve karıştırma gürültüsü olur, kalibrasyona girmez")
    ap.add_argument("--karistir", action="append", default=[], metavar="DIZIN:PAY",
                    help="--izinli ile: ek_negatif.py paketi yalnız karıştırma gürültüsü havuzuna bu payla girer "
                         "(ör. trafik gürültüsü). Varsayılan: karıştırma havuzu negatif havuzuyla aynı")
    ap.add_argument("--snr_alt", type=float, default=None,
                    help="drone örneklerinde karıştırma SNR alt sınırı (dB); varsayılan -5 (--ortam ile -8)")
    a = ap.parse_args()
    if a.karistir and not a.izinli:
        ap.error("--karistir yalnız --izinli ile kullanılır")
    if a.izinli and (a.baslangic or a.alemadi_dahil or a.kayit_yok):
        ap.error("--izinli eski ağırlık veya veri seçenekleriyle birleştirilemez")
    if a.ek_negatif and not a.izinli:
        ap.error("--ek_negatif yalnız --izinli ile kullanılır")
    a.ad = a.ad or f"{a.model}_{time.strftime('%m%d_%H%M')}"
    cikti = VERI / "egitim" / a.ad
    cikti.mkdir(parents=True, exist_ok=not a.izinli)
    json.dump(vars(a), open(cikti / "ayarlar.json", "w"), indent=2, ensure_ascii=False)

    torch.manual_seed(a.tohum)
    rng = np.random.default_rng(a.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device=cihaz).manual_seed(a.tohum)

    if a.izinli:
        ek = [(y, float(p)) for y, p in (e.rsplit(":", 1) for e in a.ek_negatif)]
        kr = [(y, float(p)) for y, p in (e.rsplit(":", 1) for e in a.karistir)]
        kaynaklar, dog, pozitif_oranlari, negatif_oranlari, gurultu_oranlari, veri_id = izinli_havuz(a.izinli, ek, kr)
        meta = {"sinif_adlari": []}
    else:
        veri_id = None
        kaynaklar, dog, pozitif_oranlari, negatif_oranlari, gurultu_oranlari, meta = eski_havuz(a)
    ozet = {k: len(v) for k, v in kaynaklar.items()} | {
        f"dog_{k}": len(v) for k, v in dog.items() if k in ("drone", "bos", "esc", "ev", "kayit")}
    print(f"Örnek sayıları: {ozet}", flush=True)
    print(f"Pozitif oranları: {pozitif_oranlari}\nNegatif oranları: {negatif_oranlari}", flush=True)
    if gurultu_oranlari is not negatif_oranlari and gurultu_oranlari != negatif_oranlari:
        print(f"Karıştırma gürültüsü oranları: {gurultu_oranlari}", flush=True)
    ornekleyici = Ornekleyici(kaynaklar, negatif_oranlari, gurultu_oranlari, rng, pozitif_oranlari)

    # model
    model = model_kur(a.model)
    if a.baslangic:
        ck = torch.load(a.baslangic, map_location="cpu", weights_only=True)
        if ck["model_adi"] != a.model:
            raise SystemExit(f"--baslangic {ck['model_adi']} modeli, --model {a.model} verilmiş")
        model.load_state_dict(ck["agirliklar"])
        print(f"Başlangıç ağırlıkları: {a.baslangic} (adım {ck.get('adim')})", flush=True)
    model = model.to(cihaz)
    logmel = LogMel().to(cihaz)
    ogretmen = None
    if a.ogretmen:
        ck = torch.load(a.ogretmen, map_location="cpu", weights_only=True)
        if a.izinli and ck.get("veri_id") != veri_id:
            raise SystemExit("Öğretmen aynı izinli paketle eğitilmemiş")
        ogretmen = model_kur(ck["model_adi"]).to(cihaz)
        ogretmen.load_state_dict(ck["agirliklar"])
        ogretmen.eval()
        print(f"Öğretmen: {ck['model_adi']} ({a.ogretmen})")
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model {a.model}: {n_param:.2f}M parametre, cihaz {cihaz}", flush=True)

    ema = None
    if a.ema > 0:
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    zamanlama = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.isinma) * 0.5 * (1 + math.cos(math.pi * min(s, a.adim) / a.adim)))
    olcek = torch.amp.GradScaler(enabled=cihaz.type == "cuda")
    gunluk = open(cikti / "gunluk.jsonl", "a")
    en_iyi = -1e9
    t0 = time.time()
    kayip_ort = 0.0
    for adim in range(1, a.adim + 1):
        x16, n_sent, y, gur = ornekleyici.batch(a.batch)
        x = x16.to(cihaz, non_blocking=True).float() / 32768.0
        x = torch.cat([x, sentetik_ruzgar(n_sent, cihaz, g)])
        gur = gur.to(cihaz, non_blocking=True).float() / 32768.0
        y = y.to(cihaz)
        x = artir(x, y, gur, g, cihaz, ortam=a.ortam, mikrofon=a.mikrofon, snr_alt=a.snr_alt)
        with torch.no_grad():
            m = frekans_kaydirmali_logmel(logmel, x, g, cihaz, a.frekans_kaydir) if a.frekans_kaydir > 0 else logmel(x)
            m = spec_augment(m, g, cihaz)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz.type == "cuda"):
            logit, _ = model(m)
            kayip = F.cross_entropy(logit.float(), y, label_smoothing=0.05)
            if ogretmen is not None:
                with torch.no_grad():
                    t_logit, _ = ogretmen(m)
                T = a.kd_sicaklik
                kd = F.kl_div(F.log_softmax(logit.float() / T, 1), F.softmax(t_logit.float() / T, 1),
                              reduction="batchmean") * T * T
                kayip = (1 - a.kd_agirlik) * kayip + a.kd_agirlik * kd
        opt.zero_grad(set_to_none=True)
        olcek.scale(kayip).backward()
        olcek.step(opt)
        olcek.update()
        zamanlama.step()
        if ema is not None:
            with torch.no_grad():
                d = min(a.ema, (1 + adim) / (10 + adim))
                for pe, pm in zip(ema.state_dict().values(), model.state_dict().values()):
                    if pe.dtype.is_floating_point:
                        pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                    else:
                        pe.copy_(pm)
        kayip_ort = 0.98 * kayip_ort + 0.02 * kayip.item() if adim > 1 else kayip.item()
        if adim % 100 == 0:
            print(f"adım {adim}/{a.adim}  kayıp {kayip_ort:.4f}  lr {zamanlama.get_last_lr()[0]:.2e}  "
                  f"{(time.time() - t0) / adim:.3f} s/adım", flush=True)
        if adim % a.dogrula_her == 0 or adim == a.adim:
            degerlenen = ema if ema is not None else model
            sonuc = degerlendir(degerlenen, logmel, dog, meta["sinif_adlari"], cihaz)
            sonuc["adim"] = adim
            print("DOĞRULAMA", json.dumps(sonuc, ensure_ascii=False), flush=True)
            gunluk.write(json.dumps(sonuc, ensure_ascii=False) + "\n")
            gunluk.flush()
            ck = {"model_adi": a.model, "agirliklar": degerlenen.state_dict(), "adim": adim, "sonuc": sonuc}
            if veri_id:
                ck["veri_id"] = veri_id
            torch.save(ck, cikti / "son.pt")
            if sonuc["skor"] > en_iyi:
                en_iyi = sonuc["skor"]
                torch.save(ck, cikti / "en_iyi.pt")
                print(f"  -> en iyi model kaydedildi (skor {en_iyi:.4f})", flush=True)
    print(f"Bitti: {cikti}  ({(time.time() - t0) / 60:.1f} dk)")


if __name__ == "__main__":
    main()
