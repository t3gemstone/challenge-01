"""Ses -> log-mel öznitelik. Yalnızca numpy/scipy kullanır (librosa gerekmez)."""
import math
import os
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SR = 16000
N_FFT = 1024
HOP = 512
N_MEL = 64
FMIN = 50.0
FMAX = 8000.0
CTX = 5  # bir örnek = art arda 5 mel çerçevesi (5*64 = 320 giriş)


def _hz2mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel2hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_bank(sr=SR, n_fft=N_FFT, n_mel=N_MEL, fmin=FMIN, fmax=FMAX):
    hz = _mel2hz(np.linspace(_hz2mel(fmin), _hz2mel(fmax), n_mel + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mel, len(bins)))
    for i in range(n_mel):
        l, c, r = hz[i:i + 3]
        fb[i] = np.maximum(0.0, np.minimum((bins - l) / (c - l), (r - bins) / (r - c)))
    return fb.astype(np.float32)


_FB = mel_bank()
_WIN = np.hanning(N_FFT).astype(np.float32)


def log_mel(x):
    """x: 1-boyutlu float dizi (SR Hz). Çıkış: (T, N_MEL) dB."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    fr = sliding_window_view(x, N_FFT)[::HOP] * _WIN
    p = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    return (10.0 * np.log10(p @ _FB.T + 1e-10)).astype(np.float32)


def yamalar(lm, ctx=CTX):
    """(T, N_MEL) -> (T-ctx+1, ctx*N_MEL) kayan pencere."""
    if len(lm) < ctx:
        lm = np.pad(lm, ((0, ctx - len(lm)), (0, 0)), mode="edge")
    w = sliding_window_view(lm, (ctx, lm.shape[1]))[:, 0]
    return np.ascontiguousarray(w.reshape(w.shape[0], -1))


def ses_yukle(yol, sr_hedef=SR, csv_sr=None):
    """.wav ya da .csv (ilk sütun = ses) dosyasını tek kanallı, sr_hedef Hz'e çevrilmiş float32 döndürür."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    yol = Path(yol)
    if yol.suffix.lower() == ".csv":
        if not csv_sr:
            raise ValueError("CSV için örnekleme hızı (csv_sr) verilmelidir")
        try:
            x = np.loadtxt(yol, delimiter=",", usecols=0)
        except ValueError:
            x = np.loadtxt(yol, delimiter=",", usecols=0, skiprows=1)
        sr = int(csv_sr)
        x = x - x.mean()
    else:
        sr, x = wavfile.read(yol)
        if x.ndim > 1:
            x = x[:, 0]
        if x.dtype == np.int16:
            x = x / 32768.0
        elif x.dtype == np.int32:
            x = x / 2147483648.0
        elif x.dtype == np.uint8:
            x = (x - 128.0) / 128.0
    x = x.astype(np.float32)
    if sr != sr_hedef:
        g = math.gcd(int(sr), int(sr_hedef))
        x = resample_poly(x, int(sr_hedef) // g, int(sr) // g).astype(np.float32)
    if os.environ.get("SES_NORM") == "1":   # klibi kendi RMS seviyesine göre normalle (mikrofon/konum kazancı farkına dayanıklılık)
        x = (x / (float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-8) * 0.05).astype(np.float32)
    return x
