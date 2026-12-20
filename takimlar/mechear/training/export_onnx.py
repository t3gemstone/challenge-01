#!/usr/bin/env python3
"""Export the classifier to ONNX for compilation with the board's TIDL tools.

    python training/export_onnx.py --checkpoint runs/baseline/best.pt

The ONNX model takes the normalised log-mel spectrogram [1, 1, n_mels, n_frames]; feature
extraction stays on the CPU (see mechear/features.py). model_meta.json holds everything the
board needs to reproduce the input: feature settings, normalisation and class names.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from mechear.features import FeatureConfig  # noqa: E402
from mechear.model import MechEarNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--out")
    ap.add_argument("--clip-seconds", type=float, default=4.0)
    ap.add_argument("--opset", type=int, default=11, help="check which opset the board's TIDL version expects")
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    fcfg = FeatureConfig(**ck["features"])
    model = MechEarNet(len(ck["classes"]), tuple(ck["widths"]), ck["dropout"]); model.load_state_dict(ck["model"]); model.eval()
    n_frames = fcfg.n_frames(int(a.clip_seconds * fcfg.sample_rate))
    dummy = torch.zeros(1, 1, fcfg.n_mels, n_frames)
    out = a.out or os.path.join(os.path.dirname(a.checkpoint), "model.onnx")
    torch.onnx.export(model, dummy, out, input_names=["logmel"], output_names=["logits"], opset_version=a.opset, do_constant_folding=True, dynamo=False)
    meta = dict(classes=ck["classes"], features=ck["features"], mean=ck["mean"], std=ck["std"], clip_seconds=a.clip_seconds,
                input_shape=[1, 1, fcfg.n_mels, n_frames], opset=a.opset, val_macro_f1=ck.get("val_macro_f1"))
    json.dump(meta, open(os.path.join(os.path.dirname(out), "model_meta.json"), "w"), indent=2)
    print(f"wrote {out}  input {meta['input_shape']}")
    try:                                    # optional check: ONNX output equals PyTorch output
        import onnxruntime as ort
        x = np.random.default_rng(0).standard_normal(dummy.shape).astype(np.float32)
        diff = np.abs(ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"logmel": x})[0] - model(torch.from_numpy(x)).detach().numpy()).max()
        print(f"onnxruntime check: max |difference| = {diff:.2e}")
    except ImportError:
        print("onnxruntime not installed; skipped the numerical check")


if __name__ == "__main__":
    main()
