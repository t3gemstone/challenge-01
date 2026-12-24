"""Direction of arrival (azimuth) for a circular microphone array, SRP-PHAT in the frequency domain.

Angles are in degrees, measured clockwise from the forward axis of the device (the direction
of microphone M1). All microphones sit at the same height, so only azimuth is estimated.

Three delay models are available:
  free      microphones in free field (open ring)
  cylinder  microphones flush on a rigid cylinder: sound reaches the shadow side by
            travelling around the surface (creeping-wave approximation)
  table     measured delays loaded from a calibration file (see calibration_template)
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

SPEED_OF_SOUND = 343.0


def arrival_delays(azimuth_deg, mic_angles_deg, radius_m: float, model: str = "cylinder") -> np.ndarray:
    """Arrival time at each microphone relative to the array centre, shape (n_angles, n_mics), seconds."""
    az = np.atleast_1d(np.asarray(azimuth_deg, dtype=np.float64))[:, None]
    mic = np.asarray(mic_angles_deg, dtype=np.float64)[None, :]
    alpha = np.deg2rad(np.abs((az - mic + 180.0) % 360.0 - 180.0))          # 0..pi between source and mic
    if model == "free":
        return -(radius_m / SPEED_OF_SOUND) * np.cos(alpha)
    if model == "cylinder":
        lit = -(radius_m / SPEED_OF_SOUND) * np.cos(alpha)                    # direct path
        shadow = (radius_m / SPEED_OF_SOUND) * (alpha - np.pi / 2)            # around the surface
        return np.where(alpha <= np.pi / 2, lit, shadow)
    raise ValueError(f"unknown delay model: {model}")


class SrpPhat:
    """Steered response power with PHAT weighting over all microphone pairs."""

    def __init__(self, mic_angles_deg, radius_m: float, sample_rate: int = 16000, n_fft: int = 2048,
                 band_hz=(300.0, 4000.0), step_deg: float = 5.0, model: str = "cylinder", calibration: str | None = None):
        self.sr, self.n_fft = sample_rate, n_fft
        self.n_mics = len(mic_angles_deg)
        self.pairs = list(combinations(range(self.n_mics), 2))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
        self.band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
        f = freqs[self.band]
        if model == "table":
            cal = np.load(calibration)                                         # azimuths_deg (A,), pair_delays_s (A, P)
            self.azimuths = cal["azimuths_deg"].astype(np.float64)
            pair_tau = cal["pair_delays_s"].astype(np.float64)
        else:
            self.azimuths = np.arange(0.0, 360.0, step_deg)
            t = arrival_delays(self.azimuths, mic_angles_deg, radius_m, model)
            pair_tau = np.stack([t[:, i] - t[:, j] for i, j in self.pairs], axis=1)
        # x_i(t) = s(t - t_i)  ->  X_i X_j* has phase -2*pi*f*(t_i - t_j); the steering term undoes it
        self.steer = np.exp(2j * np.pi * pair_tau[:, :, None] * f[None, None, :]).astype(np.complex64)   # (A, P, F)
        self.window = np.hanning(n_fft).astype(np.float32)

    def power_map(self, x: np.ndarray) -> np.ndarray:
        """x: (n_samples, n_mics) float. Returns steered power per candidate azimuth."""
        n_frames = max(1, (len(x) - self.n_fft) // (self.n_fft // 2) + 1)
        acc = np.zeros((len(self.pairs), int(self.band.sum())), dtype=np.complex64)
        for k in range(n_frames):
            seg = x[k * self.n_fft // 2: k * self.n_fft // 2 + self.n_fft]
            if len(seg) < self.n_fft:
                break
            spec = np.fft.rfft(seg * self.window[:, None], axis=0)[self.band].T          # (M, F)
            for p, (i, j) in enumerate(self.pairs):
                c = spec[i] * np.conj(spec[j])
                acc[p] += c / (np.abs(c) + 1e-12)
        return np.real(np.einsum("apf,pf->a", self.steer, acc)) / (n_frames * acc.size)

    def estimate(self, x: np.ndarray):
        """Returns (azimuth_deg, sharpness, power_map). sharpness: peak relative to the map's spread, 0..1."""
        pm = self.power_map(x)
        k = int(np.argmax(pm))
        a, b, c = pm[k - 1], pm[k], pm[(k + 1) % len(pm)]                                 # parabolic peak refinement
        step = (self.azimuths[1] - self.azimuths[0]) if len(self.azimuths) > 1 else 0.0
        denom = a - 2 * b + c
        offset = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
        azimuth = float((self.azimuths[k] + np.clip(offset, -0.5, 0.5) * step) % 360.0)
        spread = float(pm.max() - np.median(pm))
        sharpness = float(np.clip(spread / (abs(pm.max()) + 1e-9), 0.0, 1.0))
        return azimuth, sharpness, pm


def simulate_array(mono: np.ndarray, azimuth_deg: float, mic_angles_deg, radius_m: float, sample_rate: int = 16000,
                   model: str = "cylinder") -> np.ndarray:
    """Delay a mono signal per microphone (fractional delays in the frequency domain). Returns (n, n_mics)."""
    t = arrival_delays(azimuth_deg, mic_angles_deg, radius_m, model)[0]
    spec = np.fft.rfft(mono)
    f = np.fft.rfftfreq(len(mono), 1.0 / sample_rate)
    return np.stack([np.fft.irfft(spec * np.exp(-2j * np.pi * f * d), n=len(mono)) for d in t], axis=1).astype(np.float32)
