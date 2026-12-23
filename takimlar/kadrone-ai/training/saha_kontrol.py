"""Kaydedilen işaretsiz canlı ölçüm girdisini tek kare olarak tekrar değerlendir."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_maske import Segmenter
from olc import measure, measurement_fields
from lens import calibrate
from saha import alanda


def replay(path, model):
    with np.load(path, allow_pickle=False) as data:
        matrix = data["matrix"]
        image, empty = data["image"], data["background"]
        original = alanda(measure(image,empty,matrix,model),matrix)
        lens = calibrate(data["reference"],matrix)
        items = original
        if lens is not None:
            items = alanda(measure(lens.correct(image),lens.correct(empty),lens.matrix,model),lens.matrix)
        return {"dosya": path.name, "canli": json.loads(str(data["parts"])),
                "radyal_k": lens.k if lens else None,
                "duzeltmesiz": [measurement_fields(x) for x in original],
                "tek_kare": [measurement_fields(x) for x in items]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kayit", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, default=ROOT / "model/nesne-maske.onnx")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    model = Segmenter(args.model)
    print(json.dumps([replay(p, model) for p in args.kayit], indent=2,
                     default=lambda x: x.tolist(), allow_nan=False))
