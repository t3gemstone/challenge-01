"""Audio helpers shared by dataset preparation and (later) on-the-fly augmentation."""
from __future__ import annotations

import subprocess
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def to_mono(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 1 else x.mean(axis=1)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    """Load any audio file as mono float32 at `sr`. Falls back to ffmpeg (e.g. mp3)."""
    try:
        x, sr_in = sf.read(path, dtype="float32", always_2d=False)
        return resample(to_mono(x), sr_in, sr)
    except Exception:
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()


def active_rms(x: np.ndarray, sr: int = 16000, frame_ms: float = 25.0, floor_db: float = 40.0) -> float:
    """RMS over 'active' frames only (within `floor_db` of the loudest frame).

    Keeps zero-padded or mostly silent clips from skewing the SNR."""
    n = max(1, int(sr * frame_ms / 1000))
    if len(x) < n:
        return float(np.sqrt(np.mean(x ** 2) + 1e-12))
    frames = x[: len(x) // n * n].reshape(-1, n)
    energy = (frames ** 2).mean(axis=1)
    peak = energy.max()
    if peak <= 0:
        return 0.0
    active = energy > peak * 10 ** (-floor_db / 10)
    return float(np.sqrt(energy[active].mean()))


def fit_length(x: np.ndarray, n: int, offset: int | None = None) -> np.ndarray:
    """Crop to the highest-energy window if longer than n; zero-pad if shorter.

    `offset` is the pad position for short clips (None = centred)."""
    if len(x) > n:
        c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
        start = int(np.argmax(c[n:] - c[:-n]))
        return x[start : start + n]
    if len(x) < n:
        pad = n - len(x)
        left = pad // 2 if offset is None else min(max(offset, 0), pad)
        return np.pad(x, (left, pad - left))
    return x


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float, sr: int = 16000, peak: float = 0.99):
    """Overlay `noise` on `signal` at the requested SNR (signal level measured on active frames).

    Returns (mixture, noise_gain, output_scale). The mixture is scaled down only if it would clip."""
    s_rms = active_rms(signal, sr)
    n_rms = float(np.sqrt(np.mean(noise ** 2) + 1e-12))
    gain = s_rms / (n_rms * 10 ** (snr_db / 20))
    mix = signal + gain * noise
    m = float(np.abs(mix).max())
    scale = peak / m if m > peak else 1.0
    return (mix * scale).astype(np.float32), gain, scale
