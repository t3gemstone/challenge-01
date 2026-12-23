"""Log-Mel spektrogram çıkarımı: eğitimde ve kartta AYNI kod/sabitler kullanılır.

Yalnızca numpy gerektirir (kartta ek paket yok). Eğitim tarafı (training/) aynı mel filtre matrisini
`mel_filtre_matrisi()` ile alıp torch üzerinde GPU'da hesaplar; `training/ozellik_testi.py` iki
yolun aynı sonucu verdiğini denetler.

Giriş : 16 kHz mono, float32, [-1, 1] aralığında PENCERE_ORNEK (=8000, 0.5 s) uzunluğunda sinyal
Çıkış : (N_MELS, KARE_SAYISI) = (128, 51) float32, modele (1, 1, 128, 51) olarak verilir
Önişleme EfficientAT ile aynı biçimdedir: ön-vurgu -> STFT -> mel -> log -> (x + 4.5) / 5
"""
from __future__ import annotations

import numpy as np

ORNEKLEME_HIZI = 16000
PENCERE_SN = 0.5
PENCERE_ORNEK = int(ORNEKLEME_HIZI * PENCERE_SN)  # 8000
N_FFT = 1024
PENCERE_BOYU = 400   # 25 ms
ADIM = 160           # 10 ms
N_MELS = 128
F_MIN = 0.0
F_MAX = ORNEKLEME_HIZI / 2
ON_VURGU = 0.97
KARE_SAYISI = 1 + PENCERE_ORNEK // ADIM  # 51 (center=True)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filtre_matrisi() -> np.ndarray:
    """(N_MELS, N_FFT//2+1) üçgen mel filtreleri (HTK mel ölçeği, alan normalizasyonu yok)."""
    fft_frek = np.linspace(0.0, ORNEKLEME_HIZI / 2, N_FFT // 2 + 1)
    mel_noktalari = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2)
    hz = _mel_to_hz(mel_noktalari)
    alt, orta, ust = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    yukselen = (fft_frek[None, :] - alt) / (orta - alt)
    dusen = (ust - fft_frek[None, :]) / (ust - orta)
    return np.maximum(0.0, np.minimum(yukselen, dusen)).astype(np.float32)


def hann_penceresi() -> np.ndarray:
    """N_FFT uzunluğunda, ortasına PENCERE_BOYU'luk periyodik Hann yerleştirilmiş pencere (torch.stft ile aynı)."""
    n = np.arange(PENCERE_BOYU)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / PENCERE_BOYU)
    sol = (N_FFT - PENCERE_BOYU) // 2
    tam = np.zeros(N_FFT, dtype=np.float64)
    tam[sol:sol + PENCERE_BOYU] = w
    return tam


_MEL = mel_filtre_matrisi()
# Mel filtreleri 16'lık bloklar halinde, her blok yalnız sıfırdan farklı FFT aralığıyla çarpılır. 20 Ara, O1:
# filtre başına döngüye göre log-mel 9,73 -> 6,77 ms, test paketinin 8.200 penceresinde çıktı bit bit aynı.
# Tek büyük matris çarpımı kullanılmaz: OpenBLAS onu çok iş parçacığına bölüyor, iş parçacıkları TIDL beklerken
# de CPU yakıyor (ölçümde pencere başına 42 ms ve 84 ms CPU'ya kadar çıktı).
_MEL_BLOK = []
for _b in range(0, N_MELS, 16):
    _nz = np.flatnonzero(_MEL[_b:_b + 16].any(axis=0))
    _MEL_BLOK.append((_b, int(_nz[0]), int(_nz[-1]) + 1,
                      np.ascontiguousarray(_MEL[_b:_b + 16, _nz[0]:_nz[-1] + 1], dtype=np.float64)))
_PENCERE = hann_penceresi()


def log_mel(sinyal: np.ndarray) -> np.ndarray:
    """Tek pencere için log-mel. sinyal: (PENCERE_ORNEK,) float. Dönüş: (N_MELS, KARE_SAYISI) float32."""
    x = np.asarray(sinyal, dtype=np.float64)
    if x.shape[-1] != PENCERE_ORNEK:
        raise ValueError(f"{PENCERE_ORNEK} örnek bekleniyordu, {x.shape[-1]} geldi")
    x = np.concatenate([x[:1], x[1:] - ON_VURGU * x[:-1]])
    pad = N_FFT // 2
    x = np.pad(x, (pad, pad), mode="reflect")
    kareler = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::ADIM]  # (KARE_SAYISI, N_FFT)
    guc = np.abs(np.fft.rfft(kareler * _PENCERE, axis=-1)) ** 2              # (KARE, N_FFT/2+1)
    guc = guc.T
    mel = np.empty((N_MELS, guc.shape[1]))                                  # (N_MELS, KARE)
    for b, bas, son, w in _MEL_BLOK:
        mel[b:b + len(w)] = w @ guc[bas:son]
    return ((np.log(mel + 1e-5) + 4.5) / 5.0).astype(np.float32)
