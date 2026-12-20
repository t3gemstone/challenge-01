import os

import yaml

from mechear.doa import SrpPhat
from mechear.engine import Classifier
from mechear.sources import make_source
from System.RingBuffer import RingBuffer
from System.Workers import CaptureWorker, ClassifyWorker, DoaWorker


def LoadConfig(root, path=None):
    return yaml.safe_load(open(path or os.path.join(root, "configs", "live.yaml"), encoding="utf-8"))


class Pipeline:
    """Builds the source, the models and the three worker threads for one run."""

    def __init__(self, cfg, root, source_kind, provider):
        self.cfg, self.root = cfg, root
        full = lambda p: p if os.path.isabs(p) else os.path.join(root, p)
        e = cfg["engine"]
        tidl = {k: (full(v) if k == "artifacts_folder" else v) for k, v in (e.get("tidl_options") or {}).items()}
        self.classifier = Classifier(full(cfg["model"]), provider, e.get("threads", 2), tidl)
        self.source = make_source(cfg, source_kind, root)
        sr = cfg["audio"]["sample_rate"]
        self.ring = RingBuffer(self.classifier.n_samples + sr, self.source.channels)

        self.capture = CaptureWorker(self.source, self.ring)
        self.classify = ClassifyWorker(self.classifier, self.ring, cfg["classifier"])
        self.doa = None
        d = cfg["doa"]
        if d.get("enabled", True) and self.source.channels == len(d["mic_angles_deg"]):
            cal = full(d["calibration"]) if d.get("calibration") else None
            est = SrpPhat(d["mic_angles_deg"], d["radius_m"], sr, d.get("n_fft", 2048), d["band_hz"], d["step_deg"],
                          "table" if cal else d["model"], cal)
            self.doa = DoaWorker(est, self.ring, d, cfg["classifier"]["min_level_dbfs"])

    def Workers(self):
        return [w for w in (self.capture, self.classify, self.doa) if w is not None]

    def Start(self):
        for w in self.Workers():
            w.start()

    def Stop(self):
        for w in reversed(self.Workers()):
            w.Stop()
