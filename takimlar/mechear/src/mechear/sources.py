"""Audio sources for the live application. Every source yields float32 blocks of shape (block, channels).

  MicSource   ALSA capture through sounddevice (the INMP441 array on McASP0, or any USB microphone)
  FileSource  plays a wav file in a loop at real-time speed (mono or multi-channel)
  SimSource   builds a multi-channel scene (one channel per microphone) from mono dataset clips: each clip arrives from a new
              azimuth, optionally mixed with platform noise that is identical on all channels
"""
from __future__ import annotations

import glob
import os
import queue
import random
import time

import numpy as np

from .doa import simulate_array


def read_wav(path: str, sample_rate: int) -> np.ndarray:
    """Returns float32 (n, channels). The file must already be at sample_rate."""
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != sample_rate:
        raise ValueError(f"{path}: {sr} Hz, expected {sample_rate} Hz")
    return x


class _Paced:
    """Hands out blocks from a generator of long arrays at real-time speed."""

    def __init__(self, sample_rate: int, block: int):
        self.sr, self.block = sample_rate, block
        self._buf = np.zeros((0, 1), np.float32)
        self._next = None

    def _more(self) -> np.ndarray:
        raise NotImplementedError

    def start(self):
        self._next = time.monotonic()

    def stop(self):
        pass

    def read(self) -> np.ndarray:
        while len(self._buf) < self.block:
            more = self._more()
            self._buf = more if len(self._buf) == 0 else np.concatenate([self._buf, more])
        out, self._buf = self._buf[:self.block], self._buf[self.block:]
        self._next += self.block / self.sr
        delay = self._next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            self._next = time.monotonic()                 # fell behind; do not try to catch up
        return out


class FileSource(_Paced):
    def __init__(self, path: str, sample_rate: int, block: int):
        super().__init__(sample_rate, block)
        self.data = read_wav(path, sample_rate)
        self.channels = self.data.shape[1]
        self.truth = None

    def _more(self):
        return self.data


class SimSource(_Paced):
    def __init__(self, clips_dir: str, sample_rate: int, block: int, mic_angles_deg, radius_m: float, model: str = "cylinder",
                 noise_file: str | None = None, snr_db: float = 0.0, azimuth_step_deg: float = 45.0, seed: int = 0):
        super().__init__(sample_rate, block)
        self.files = sorted(glob.glob(os.path.join(clips_dir, "*.wav")))
        if not self.files:
            raise FileNotFoundError(f"no wav files in {clips_dir}")
        self.rng = random.Random(seed)
        self.mics, self.radius, self.model = list(mic_angles_deg), radius_m, model
        self.channels = len(self.mics)
        self.noise = read_wav(noise_file, sample_rate)[:, 0] if noise_file else None
        self.snr_db, self.step = snr_db, azimuth_step_deg
        self.azimuth, self._npos = 0.0, 0
        self.truth = None                                  # (file name, azimuth) of the clip now playing

    def _more(self):
        path = self.rng.choice(self.files)
        mono = read_wav(path, self.sr)[:, 0]
        self.azimuth = (self.azimuth + self.step) % 360.0
        x = simulate_array(mono, self.azimuth, self.mics, self.radius, self.sr, self.model)
        if self.noise is not None:
            idx = (self._npos + np.arange(len(mono))) % len(self.noise)
            self._npos = int((self._npos + len(mono)) % len(self.noise))
            n = self.noise[idx]
            gain = np.sqrt(np.mean(mono ** 2) + 1e-12) / (np.sqrt(np.mean(n ** 2) + 1e-12) * 10 ** (self.snr_db / 20.0))
            x = x + (gain * n)[:, None]                    # platform noise: same signal on every microphone
            x = x / max(1.0, float(np.abs(x).max()))
        self.truth = (os.path.basename(path), self.azimuth)
        return x.astype(np.float32)


class ArecordStream:
    """Captures through the arecord command line tool and calls callback(block) with float32 (frames, channels) blocks.
    Used instead of sounddevice/PortAudio for the McASP0 card, where PortAudio delivers only the first few periods
    while arecord streams correctly."""

    def __init__(self, device: str, channels: int, rate: int, frames: int, callback, fmt: str = "S24_LE"):
        self.device, self.channels, self.rate, self.frames, self.callback, self.fmt = device, channels, rate, frames, callback, fmt
        self._proc = None
        self._thread = None

    def start(self):
        import subprocess
        import threading

        cmd = ["arecord", "-q", "-D", str(self.device), "-c", str(self.channels), "-r", str(self.rate), "-f", self.fmt, "-t", "raw"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        width = 2 if self.fmt == "S16_LE" else 4
        need = self.frames * self.channels * width
        f = self._proc.stdout
        while self._proc is not None:
            buf = bytearray()
            while len(buf) < need:
                chunk = f.read(need - len(buf))
                if not chunk:
                    return
                buf += chunk
            if width == 2:
                x = np.frombuffer(bytes(buf), dtype="<i2").astype(np.float32) / 32768.0
            else:
                v = np.frombuffer(bytes(buf), dtype="<i4")
                if self.fmt == "S24_LE":
                    v = (v << 8) >> 8
                    x = v.astype(np.float32) / 8388608.0
                else:
                    x = v.astype(np.float32) / 2147483648.0
            self.callback(x.reshape(-1, self.channels))

    def stop(self):
        p, self._proc = self._proc, None
        if p is not None:
            p.terminate()
            try:
                p.wait(timeout=2)
            except Exception:
                p.kill()


class MicSource:
    """Captures at capture_rate (what the sound card really supports) and, when that differs from sample_rate,
    resamples in software with a streaming resampler (soxr), so the model always receives sample_rate blocks."""

    def __init__(self, device, channels: int, sample_rate: int, block: int, channel_map=None, capture_rate=None,
                 backend: str = "sounddevice", capture_format: str = "S24_LE"):
        self.device, self.channels_in, self.sr, self.block = device, channels, sample_rate, block
        self.capture_rate = int(capture_rate or sample_rate)
        self.backend, self.capture_format = backend or "sounddevice", capture_format or "S24_LE"
        self.map = list(channel_map) if channel_map else list(range(channels))
        self.channels = len(self.map)
        self.truth = None
        self._q: queue.Queue = queue.Queue(maxsize=50)
        self._stream = None
        self._rs = None
        self._buf = np.zeros((0, self.channels), np.float32)
        self.overflows = 0

    def _callback(self, indata, frames, t, status):
        if status:
            self.overflows += 1
        try:
            self._q.put_nowait(indata.copy())
        except queue.Full:
            self.overflows += 1

    def start(self):
        if self.capture_rate != self.sr:
            import soxr

            self._rs = soxr.ResampleStream(self.capture_rate, self.sr, self.channels, dtype="float32", quality="HQ")
        cap_block = int(round(self.block * self.capture_rate / self.sr))
        if self.backend == "arecord":
            self._stream = ArecordStream(self.device, self.channels_in, self.capture_rate, cap_block,
                                         lambda b: self._callback(b, len(b), None, None), self.capture_format)
            self._stream.start()
            return
        import sounddevice as sd

        self._stream = sd.InputStream(device=self.device, channels=self.channels_in, samplerate=self.capture_rate,
                                      blocksize=cap_block, dtype="float32", callback=self._callback)
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            if hasattr(self._stream, "close"):
                self._stream.close()
            self._stream = None

    def read(self) -> np.ndarray:
        if self._rs is None:
            return self._q.get(timeout=2.0)[:, self.map]
        while len(self._buf) < self.block:
            x = np.ascontiguousarray(self._q.get(timeout=2.0)[:, self.map], dtype=np.float32)
            y = self._rs.resample_chunk(x)
            if len(y):
                self._buf = np.concatenate([self._buf, y.reshape(-1, self.channels)])
        out, self._buf = self._buf[:self.block], self._buf[self.block:]
        return out


def make_source(cfg: dict, kind: str, root: str):
    a, d, s = cfg["audio"], cfg["doa"], cfg["sim"]
    block = int(a["sample_rate"] * a["block_ms"] / 1000)
    full = lambda p: p if (p is None or os.path.isabs(p)) else os.path.join(root, p)
    if kind == "mic":
        return MicSource(a["device"], a["channels"], a["sample_rate"], block, a.get("channel_map"), a.get("capture_rate"),
                         a.get("backend", "sounddevice"), a.get("capture_format", "S24_LE"))
    if kind == "file":
        return FileSource(full(a["file"]), a["sample_rate"], block)
    if kind == "sim":
        return SimSource(full(s["clips_dir"]), a["sample_rate"], block, d["mic_angles_deg"], d["radius_m"], s.get("model", "cylinder"),
                         full(s.get("noise_file")), s.get("snr_db", 0.0), s.get("azimuth_step_deg", 45.0))
    raise ValueError(kind)
