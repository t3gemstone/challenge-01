#!/usr/bin/env python3
"""Evaluate a checkpoint on a split and report results by condition and SNR.

    python training/evaluate.py --checkpoint runs/baseline/best.pt --split test
Writes results.json, results_by_snr.csv and confusion.csv next to the checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from mechear.data import CachedClips  # noqa: E402
from mechear.features import FeatureConfig  # noqa: E402
from mechear.metrics import confusion, f1_per_class, macro_f1  # noqa: E402
from mechear.model import LogMel, MechEarNet  # noqa: E402


def load_checkpoint(path: str, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = MechEarNet(len(ck["classes"]), tuple(ck["widths"]), ck["dropout"]).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    frontend = LogMel(FeatureConfig(**ck["features"]), ck["mean"], ck["std"]).to(device)
    return model, frontend, ck


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--cache-dir"); ap.add_argument("--batch-size", type=int, default=256); ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    model, frontend, ck = load_checkpoint(a.checkpoint, device)
    classes, k = ck["classes"], len(ck["classes"])
    ds = CachedClips(os.path.expanduser(a.cache_dir or ck["config"]["cache_dir"]), a.split)
    assert ds.classes == classes, "cache and checkpoint disagree on the class list"
    ys, ps, idx = [], [], []
    with torch.no_grad():
        for x, y, i in DataLoader(ds, batch_size=a.batch_size, num_workers=a.num_workers):
            ps.append(model(frontend(x.to(device))).argmax(1).cpu()); ys.append(y); idx.append(i)
    y, p, idx = torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(idx).numpy()
    rows = [ds.row(int(i)) for i in idx]
    noise = np.asarray([r["noise_type"] for r in rows]); snr = np.asarray([r["snr_db"] for r in rows])

    def score(mask):
        return dict(n=int(mask.sum()), macro_f1=round(macro_f1(y[mask], p[mask], k), 4), accuracy=round(float((y[mask] == p[mask]).mean()), 4))

    res = dict(checkpoint=a.checkpoint, split=a.split, overall=score(np.ones(len(y), bool)), raw=score(noise == "none"), by_noise={}, by_snr=[])
    for nt in sorted(set(noise) - {"none"}):
        res["by_noise"][nt] = score(noise == nt)
        for s in sorted(set(snr[noise == nt]), key=float):
            res["by_snr"].append(dict(noise_type=nt, snr_db=float(s), **score((noise == nt) & (snr == s))))
    f1 = f1_per_class(y, p, k)
    res["f1_per_class"] = {c: (None if np.isnan(v) else round(float(v), 4)) for c, v in zip(classes, f1)}
    speech = [i for i, c in enumerate(classes) if c.startswith("speech_") or c == "human_voice"]
    if speech:                              # speech vs everything else, and language among detected speech
        ys_, ps_ = np.isin(y, speech), np.isin(p, speech)
        tp = int((ys_ & ps_).sum())
        res["speech_detection"] = dict(precision=round(tp / max(int(ps_.sum()), 1), 4), recall=round(tp / max(int(ys_.sum()), 1), 4))
        if len(speech) > 1:
            both = ys_ & ps_
            res["language_accuracy_given_speech_detected"] = round(float((y[both] == p[both]).mean()), 4) if both.any() else None

    out = os.path.dirname(a.checkpoint)
    json.dump(res, open(os.path.join(out, f"results_{a.split}.json"), "w"), indent=2)
    with open(os.path.join(out, f"results_by_snr_{a.split}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["noise_type", "snr_db", "n", "macro_f1", "accuracy"]); w.writeheader(); w.writerows(res["by_snr"])
    with open(os.path.join(out, f"confusion_{a.split}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["true \\ predicted", *classes])
        for c, r in zip(classes, confusion(y, p, k)):
            w.writerow([c, *r.tolist()])

    print(f"\n{a.split}: overall macro-F1 {res['overall']['macro_f1']:.3f}, accuracy {res['overall']['accuracy']:.3f}  (n={len(y)})")
    print(f"raw (no noise): macro-F1 {res['raw']['macro_f1']:.3f}, accuracy {res['raw']['accuracy']:.3f}")
    print("\nmacro-F1 by SNR\n  noise    " + "".join(f"{float(s):>8.0f}" for s in sorted({r['snr_db'] for r in res['by_snr']})) + "   dB")
    for nt in res["by_noise"]:
        print(f"  {nt:<8} " + "".join(f"{r['macro_f1']:>8.3f}" for r in res["by_snr"] if r["noise_type"] == nt))
    print("\nF1 per class: " + ", ".join(f"{c} {v:.2f}" for c, v in res["f1_per_class"].items() if v is not None))
    for key in ("speech_detection", "language_accuracy_given_speech_detected"):
        if key in res:
            print(f"{key}: {res[key]}")


if __name__ == "__main__":
    main()
