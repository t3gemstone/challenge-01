"""Gerçek ortam koşullarının ses üzerindeki etkisini taklit eden dönüşümler (numpy, 16 kHz).

Hem dayanıklılık analizinde (dayaniklilik.py: model bu koşullarda ne kadar iyi?) hem de egit.py'deki
eşdeğer torch veri artırmasının parametrelerini seçmek için kullanılır.

  hoparlor   : telefon / küçük hoparlörden çalma: bant geçiren (bas yok) + hafif doyma (demo böyle yapılacak)
  yanki      : oda yankısı, sentetik oda dürtü yanıtı (üstel sönümlü gürültü + doğrudan yol), RT60 saniye
  seviye     : sesin tepe düzeyi (dBFS): uzaktaki drone daha sessizdir
  mesafe     : uzaklık: seviye düşer, havada yüksek frekanslar söner, ortam gürültüsü öne çıkar
  karistir   : başka bir sesle (fan, fön ...) verilen SNR'da karışım: drone uçarken fan da açık
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 16000


def tepe_ayarla(x: np.ndarray, dbfs: float) -> np.ndarray:
    return x / (np.abs(x).max() + 1e-9) * 10 ** (dbfs / 20)


def hoparlor(x: np.ndarray, alt_hz: float = 300.0, ust_hz: float = 6000.0, doyma: float = 0.3) -> np.ndarray:
    sos = butter(4, [alt_hz, min(ust_hz, SR / 2 - 100)], btype="bandpass", fs=SR, output="sos")
    y = sosfilt(sos, x)
    if doyma > 0:
        tepe = np.abs(y).max() + 1e-9
        y = np.tanh((1 + 4 * doyma) * y / tepe) / np.tanh(1 + 4 * doyma) * tepe
    return y.astype(np.float32)


def oda_yaniti(rt60: float, rng: np.random.Generator, drr_db: float = 0.0) -> np.ndarray:
    """Sentetik oda dürtü yanıtı: t=0'da doğrudan yol + üstel sönümlü (60 dB / rt60) yansımalar."""
    n = int(min(rt60, 1.2) * SR)
    t = np.arange(n) / SR
    kuyruk = rng.standard_normal(n) * np.exp(-6.908 * t / rt60)
    kuyruk[: int(0.002 * SR)] = 0  # ilk yansımalar ~2 ms sonra
    kuyruk /= np.sqrt(np.sum(kuyruk ** 2)) + 1e-9
    h = kuyruk * 10 ** (-drr_db / 20)
    h[0] = 1.0
    return h


def yanki(x: np.ndarray, rt60: float, rng: np.random.Generator, drr_db: float = 0.0) -> np.ndarray:
    y = fftconvolve(x, oda_yaniti(rt60, rng, drr_db))[: len(x)]
    return tepe_ayarla(y, 20 * np.log10(np.abs(x).max() + 1e-9)).astype(np.float32)


def seviye(x: np.ndarray, dbfs: float) -> np.ndarray:
    return tepe_ayarla(x, dbfs).astype(np.float32)


def mesafe(x: np.ndarray, metre: float, rng: np.random.Generator, ref_dbfs: float = -6.0,
           zemin_dbfs: float = -65.0) -> np.ndarray:
    """1 m'de ref_dbfs tepe düzeyindeki bir kaynağın `metre` uzaklıktan duyulan hali (kaba model):
    küresel yayılma (−20 log10 r), hava sönümü (yüksek frekans kaybı) ve sabit mikrofon/oda gürültü zemini."""
    y = tepe_ayarla(x, ref_dbfs - 20 * np.log10(max(metre, 1.0)))
    kesim = float(np.clip(8000 * 10 ** (-metre / 150), 1500, 7900))  # uzaklaştıkça tiz kaybolur
    y = sosfilt(butter(2, kesim, btype="lowpass", fs=SR, output="sos"), y)
    pembe = np.cumsum(rng.standard_normal(len(x))) * 0.02
    pembe = sosfilt(butter(1, 20, btype="highpass", fs=SR, output="sos"), pembe)
    return (y + tepe_ayarla(pembe, zemin_dbfs)).astype(np.float32)


def karistir(x: np.ndarray, gurultu: np.ndarray, snr_db: float) -> np.ndarray:
    rx = np.sqrt(np.mean(x ** 2)) + 1e-9
    rg = np.sqrt(np.mean(gurultu ** 2)) + 1e-9
    y = x + gurultu * rx / (rg * 10 ** (snr_db / 20))
    return tepe_ayarla(y, 20 * np.log10(np.abs(x).max() + 1e-9)).astype(np.float32)
