"""Cached dataset access: one int16 memmap per split plus the matching metadata rows."""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .audio import mix_at_snr


def read_metadata(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cache_paths(cache_dir: str, split: str) -> tuple[str, str]:
    return os.path.join(cache_dir, f"{split}.int16.npy"), os.path.join(cache_dir, f"{split}.csv")


class CachedClips(Dataset):
    """Rows of one split. `noise_types` filters rows, e.g. ["none"] for clean-only training."""

    def __init__(self, cache_dir: str, split: str, noise_types: list[str] | None = None):
        wav_path, csv_path = cache_paths(cache_dir, split)
        self.rows = read_metadata(csv_path)
        self.wav_path = wav_path
        self._wav = None
        with open(os.path.join(cache_dir, "classes.json")) as f:
            self.classes = json.load(f)
        keep = [i for i, r in enumerate(self.rows) if noise_types is None or r["noise_type"] in noise_types]
        self.index = np.asarray(keep, dtype=np.int64)
        self.labels = np.asarray([int(self.rows[i]["label_id"]) for i in keep], dtype=np.int64)

    @property
    def wav(self):
        if self._wav is None:                     # opened lazily so each DataLoader worker gets its own handle
            self._wav = np.load(self.wav_path, mmap_mode="r")
        return self._wav

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, k: int):
        i = int(self.index[k])
        x = torch.from_numpy(np.asarray(self.wav[i], dtype=np.float32) / 32768.0)
        return x, int(self.labels[k]), i

    def row(self, i: int) -> dict:
        return self.rows[i]


def noise_paths(cache_dir: str, noise_type: str) -> tuple[str, str]:
    return os.path.join(cache_dir, f"noise_train_{noise_type}.int16.npy"), os.path.join(cache_dir, f"noise_train_{noise_type}.bounds.npy")


class OnlineMixClips(Dataset):
    """Training set with on-the-fly overlays: every time a raw clip is drawn it is mixed with a new
    random noise segment at a new random SNR (or left clean with probability `p_clean`).
    Uses the same mix_at_snr() as the fixed val/test sets."""

    def __init__(self, cache_dir: str, noise_types: list[str], p_clean: float = 0.25,
                 snr_range_db: tuple[float, float] = (-12.0, 12.0), repeats: int = 3):
        self.base = CachedClips(cache_dir, "train", ["none"])
        self.classes, self.repeats = self.base.classes, repeats
        self.labels = np.tile(self.base.labels, repeats)
        self.p_clean, self.snr = p_clean, snr_range_db
        self.noise_types = [n for n in noise_types if n != "none"]
        self.cache_dir, self._noise = cache_dir, {}
        n = np.load(self.base.wav_path, mmap_mode="r").shape[1]
        self.starts = {}
        for nt in self.noise_types:                       # valid start ranges: segments at least one clip long
            b = np.load(noise_paths(cache_dir, nt)[1])
            b = b[b[:, 1] >= n]
            assert len(b), f"no {nt} noise segment is long enough; rebuild the cache"
            room = b[:, 1] - n + 1
            self.starts[nt] = (b[:, 0], room, np.cumsum(room) / room.sum())
        self.n = n

    def noise(self, nt: str):
        if nt not in self._noise:
            self._noise[nt] = np.load(noise_paths(self.cache_dir, nt)[0], mmap_mode="r")
        return self._noise[nt]

    def __len__(self) -> int:
        return len(self.base) * self.repeats

    def __getitem__(self, k: int):
        x, y, i = self.base[k % len(self.base)]
        if not self.noise_types or np.random.rand() < self.p_clean:
            return x, y, i
        nt = self.noise_types[np.random.randint(len(self.noise_types))]
        offs, room, cdf = self.starts[nt]
        j = min(int(np.searchsorted(cdf, np.random.rand())), len(offs) - 1)
        start = int(offs[j]) + np.random.randint(int(room[j]))
        seg = np.asarray(self.noise(nt)[start : start + self.n], dtype=np.float32) / 32768.0
        mix, _, _ = mix_at_snr(x.numpy(), seg, float(np.random.uniform(*self.snr)))
        return torch.from_numpy(mix), y, i

    def row(self, i: int) -> dict:
        return self.base.row(i)
