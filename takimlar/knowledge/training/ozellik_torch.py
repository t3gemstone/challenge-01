"""src/ozellik.py'nin GPU'da toplu (batch) çalışan torch karşılığı. Sabitler ve mel matrisi oradan gelir."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ozellik as oz  # noqa: E402


class LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mel", torch.from_numpy(oz.mel_filtre_matrisi()))
        self.register_buffer("pencere", torch.hann_window(oz.PENCERE_BOYU, periodic=True))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, PENCERE_ORNEK) float -> (B, 1, N_MELS, KARE_SAYISI)"""
        x = torch.cat([x[:, :1], x[:, 1:] - oz.ON_VURGU * x[:, :-1]], dim=1)
        spek = torch.stft(x, n_fft=oz.N_FFT, hop_length=oz.ADIM, win_length=oz.PENCERE_BOYU,
                          window=self.pencere, center=True, pad_mode="reflect", return_complex=True)
        guc = spek.real ** 2 + spek.imag ** 2                  # (B, F, T)
        mel = torch.matmul(self.mel, guc)                      # (B, N_MELS, T)
        return ((torch.log(mel + 1e-5) + 4.5) / 5.0).unsqueeze(1)
