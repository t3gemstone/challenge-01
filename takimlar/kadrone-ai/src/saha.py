"""O1 canlı ölçümünde kalibre alan ve isteğe bağlı, sınırlı saha kaydı."""
import json
from pathlib import Path
import time
import numpy as np
from olc import project, A4


def alanda(parts, matrix):
    if not parts:
        return []
    centers = project([p["center"] for p in parts], matrix)
    valid = ((centers >= 0) & (centers <= A4.max(axis=0))).all(axis=1)
    return [part for part, ok in zip(parts, valid) if ok]


class SahaKaydi:
    """Yalnız önceden açılmış kısa oturumda, aynı duruşu bir kez al."""
    def __init__(self, folder=Path("/run/gemmetric-saha")):
        self.folder = folder
        self.last = None
        self.count = 0

    def capture(self, result, frame, background, reference, matrix):
        if result.get("samples", 0) < 7:
            return
        parts = result.get("parts", [])
        if not parts:
            self.last = None
            return
        if self.count >= 12:
            return
        points = np.array([p["center"] for p in parts])
        if self.last is not None and self.last.shape == points.shape and np.max(abs(points-self.last)) < 10:
            return
        try:
            if time.time() - (self.folder/"aktif").stat().st_mtime > 600:
                return
            if len(list(self.folder.glob("*.npz"))) >= 12:
                return
            meta = json.dumps(parts, default=lambda x: x.tolist(), allow_nan=False)
            dest = self.folder/f"{time.time_ns()}.npz"
            with dest.with_suffix(".tmp").open("xb") as f:
                np.savez(f, image=frame, background=background, reference=reference,
                         matrix=matrix, parts=meta)
            dest.with_suffix(".tmp").replace(dest)
            self.last = points
            self.count += 1
            print("Saha ölçümü kaydedildi",dest.name,flush=True)
        except FileNotFoundError:
            return
        except (OSError, ValueError, TypeError) as exc:
            self.count = 12
            print("Saha kaydı durdu",exc,flush=True)
