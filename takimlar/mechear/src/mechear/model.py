"""MechEarNet: a small CNN built only from operations that edge accelerators handle well
(3x3 convolution, batch norm, ReLU, max pooling, global average pooling, one linear layer)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .features import FeatureConfig, hann_window, mel_filterbank


class LogMel(nn.Module):
    """Waveform [B, N] -> normalised log-mel [B, 1, n_mels, T]. Matches features.logmel_numpy."""

    def __init__(self, cfg: FeatureConfig, mean: float = 0.0, std: float = 1.0):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("window", torch.from_numpy(hann_window(cfg.n_fft)))
        self.register_buffer("fb", torch.from_numpy(mel_filterbank(cfg)))
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

    @torch.no_grad()
    def forward(self, wave: torch.Tensor, normalise: bool = True) -> torch.Tensor:
        # Always in float32: under mixed precision the power spectrum overflows half precision.
        with torch.autocast(wave.device.type, enabled=False):
            spec = torch.stft(wave.float(), self.cfg.n_fft, self.cfg.hop, window=self.window, center=False, return_complex=True)
            power = (spec.real ** 2 + spec.imag ** 2).float()             # [B, F, T]
            x = torch.log(torch.matmul(self.fb, power) + self.cfg.log_eps)  # [B, M, T]
            if normalise:
                x = (x - self.mean) / self.std
            return x.unsqueeze(1)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class MechEarNet(nn.Module):
    """Input: normalised log-mel [B, 1, n_mels, T]. Output: class logits [B, n_classes]."""

    def __init__(self, n_classes: int, widths=(24, 48, 96, 192), dropout: float = 0.2):
        super().__init__()
        chans = [1, *widths]
        self.features = nn.Sequential(*[_block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(widths[-1], n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


def spec_augment(x: torch.Tensor, freq_masks: int = 2, freq_width: int = 8, time_masks: int = 2, time_width: int = 40) -> torch.Tensor:
    """Replace random frequency bands and time spans (per sample) with the batch mean. Not in-place."""
    b, _, f, t = x.shape
    mask = torch.zeros(b, 1, f, t, dtype=torch.bool, device=x.device)
    fr = torch.arange(f, device=x.device).view(1, f)
    tm = torch.arange(t, device=x.device).view(1, t)
    for _ in range(freq_masks):
        w = torch.randint(0, freq_width + 1, (b, 1), device=x.device)
        s = torch.floor(torch.rand(b, 1, device=x.device) * (f - w + 1)).long()
        mask |= ((fr >= s) & (fr < s + w)).view(b, 1, f, 1)
    for _ in range(time_masks):
        w = torch.randint(0, time_width + 1, (b, 1), device=x.device)
        s = torch.floor(torch.rand(b, 1, device=x.device) * (t - w + 1)).long()
        mask |= ((tm >= s) & (tm < s + w)).view(b, 1, 1, t)
    return torch.where(mask, x.mean(), x)
