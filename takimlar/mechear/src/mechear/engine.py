"""ONNX classifier for the board: NumPy log-mel on the CPU, network through ONNX Runtime.

provider "cpu"  -> CPUExecutionProvider (works on any machine, including the board's Cortex-A53)
provider "tidl" -> TIDLExecutionProvider with the compiled artifacts; falls back to the CPU if it
                   cannot be created, and reports which provider is really in use.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .features import FeatureConfig, logmel_numpy, mel_filterbank


class Classifier:
    def __init__(self, model_path: str, provider: str = "cpu", threads: int = 2, tidl_options: dict | None = None):
        import onnxruntime as ort

        meta = json.load(open(os.path.join(os.path.dirname(model_path), "model_meta.json")))
        self.classes = list(meta["classes"])
        self.cfg = FeatureConfig(**meta["features"])
        self.mean, self.std = float(meta["mean"]), float(meta["std"])
        self.n_samples = int(round(meta["clip_seconds"] * self.cfg.sample_rate))
        self.fb = mel_filterbank(self.cfg)

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.note = ""
        providers, options = ["CPUExecutionProvider"], [{}]
        if provider == "tidl":
            if "TIDLExecutionProvider" in ort.get_available_providers():
                providers, options = ["TIDLExecutionProvider", "CPUExecutionProvider"], [dict(tidl_options or {}), {}]
            else:
                self.note = "TIDL provider not available in this onnxruntime build; using CPU"
        try:
            self.session = ort.InferenceSession(model_path, sess_options=so, providers=providers, provider_options=options)
        except Exception as e:                                   # wrong artifacts, version mismatch, ...
            self.note = f"TIDL session failed ({type(e).__name__}); using CPU"
            self.session = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.provider = self.session.get_providers()[0].replace("ExecutionProvider", "")
        self.input_name = self.session.get_inputs()[0].name

    def features(self, wave: np.ndarray) -> np.ndarray:
        """wave: mono float32, exactly n_samples long. Returns log-mel (n_mels, n_frames), not normalised."""
        return logmel_numpy(wave, self.cfg, self.fb)

    def predict(self, wave: np.ndarray):
        """Returns (probabilities, logmel, feature_ms, network_ms)."""
        t0 = time.perf_counter()
        lm = self.features(wave)
        t1 = time.perf_counter()
        x = ((lm - self.mean) / self.std)[None, None].astype(np.float32)
        logits = self.session.run(None, {self.input_name: x})[0][0]
        t2 = time.perf_counter()
        e = np.exp(logits - logits.max())
        return e / e.sum(), lm, (t1 - t0) * 1e3, (t2 - t1) * 1e3


def level_dbfs(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9))


def normalise_level(x: np.ndarray, target_dbfs: float = -22.0, max_gain_db: float = 40.0) -> np.ndarray:
    """Bring a window to the level range the network was trained on (MEMS microphones are quiet)."""
    gain_db = float(np.clip(target_dbfs - level_dbfs(x), -max_gain_db, max_gain_db))
    return np.clip(x * (10.0 ** (gain_db / 20.0)), -1.0, 1.0).astype(np.float32)
