"""Worker threads. Each one owns a single job and talks to the window only through Qt signals.

    CaptureWorker   audio source  -> ring buffer            (every block, about 100 ms)
    ClassifyWorker  ring buffer   -> class probabilities    (every hop, about 0.5 s)
    DoaWorker       ring buffer   -> azimuth                (every hop, about 0.2 s)
"""
import time

import numpy as np
from PySide6.QtCore import QThread, Signal

from mechear.engine import level_dbfs, normalise_level


class CaptureWorker(QThread):
    sig_level = Signal(float)
    sig_truth = Signal(object)
    sig_error = Signal(str)

    def __init__(self, source, ring, parent=None):
        super().__init__(parent)
        self.source, self.ring = source, ring
        self.running = False

    def run(self):
        self.running = True
        dc = np.zeros(self.ring.channels, dtype=np.float32)        # MEMS microphones carry a DC offset
        last_truth = None
        try:
            self.source.start()
            while self.running:
                block = self.source.read()
                dc = 0.98 * dc + 0.02 * block.mean(axis=0)
                block = block - dc
                self.ring.Write(block)
                self.sig_level.emit(level_dbfs(block))
                if self.source.truth != last_truth:
                    last_truth = self.source.truth
                    self.sig_truth.emit(last_truth)
        except Exception as e:
            self.sig_error.emit(f"Audio source: {type(e).__name__}: {e}")
        finally:
            try:
                self.source.stop()
            except Exception:
                pass

    def Stop(self):
        self.running = False
        self.wait(3000)


class ClassifyWorker(QThread):
    sig_result = Signal(object)        # dict: probs, logmel, level, active, feature_ms, network_ms
    sig_error = Signal(str)

    def __init__(self, classifier, ring, cfg, parent=None):
        super().__init__(parent)
        self.classifier, self.ring, self.cfg = classifier, ring, cfg
        self.running = False

    def run(self):
        self.running = True
        c = self.cfg
        smooth = None
        sr = self.classifier.cfg.sample_rate
        try:
            while self.running:
                t0 = time.monotonic()
                x = self.ring.Last(self.classifier.n_samples)
                if x is not None:
                    mono = x.mean(axis=1)
                    level = level_dbfs(mono[-sr:])                           # loudness of the last second
                    probs, logmel, f_ms, n_ms = self.classifier.predict(normalise_level(mono, c["target_rms_dbfs"], c["max_gain_db"]))
                    smooth = probs if smooth is None else c["smoothing"] * smooth + (1.0 - c["smoothing"]) * probs
                    self.sig_result.emit(dict(probs=smooth.copy(), logmel=logmel, level=level, active=level >= c["min_level_dbfs"],
                                              feature_ms=f_ms, network_ms=n_ms))
                self.msleep(max(10, int(1000 * (c["hop_s"] - (time.monotonic() - t0)))))
        except Exception as e:
            self.sig_error.emit(f"Classifier: {type(e).__name__}: {e}")

    def Stop(self):
        self.running = False
        self.wait(3000)


class DoaWorker(QThread):
    sig_direction = Signal(float, float, object)       # azimuth, sharpness, power map
    sig_error = Signal(str)

    def __init__(self, estimator, ring, cfg, min_level_dbfs, parent=None):
        super().__init__(parent)
        self.estimator, self.ring, self.cfg, self.min_level = estimator, ring, cfg, min_level_dbfs
        self.running = False

    def run(self):
        self.running = True
        n = int(self.cfg["window_s"] * self.estimator.sr)
        try:
            while self.running:
                t0 = time.monotonic()
                x = self.ring.Last(n)
                if x is not None and level_dbfs(x) >= self.min_level:
                    azimuth, sharpness, power_map = self.estimator.estimate(x)
                    self.sig_direction.emit(azimuth, sharpness, power_map)
                self.msleep(max(10, int(1000 * (self.cfg["hop_s"] - (time.monotonic() - t0)))))
        except Exception as e:
            self.sig_error.emit(f"Direction: {type(e).__name__}: {e}")

    def Stop(self):
        self.running = False
        self.wait(3000)
