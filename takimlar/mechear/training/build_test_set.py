#!/usr/bin/env python3
"""Build test-seti/ from MechEar's held-out TEST split only (never training or validation data).

Sources:
  1. dataset/processed/v1/test/raw/*.wav  (written by prepare_dataset.py: UrbanSound8K fold 10,
     ESC-50 fold 5, FLEURS official test split), 3 clips per class
  2. extra UrbanSound8K fold 10 clips (fold 10 is MechEar's test fold), N per US8K class,
     prepared exactly like prepare_dataset.py does for the test split
     (mono, 16 kHz, 4 s: highest-energy crop or centred zero padding, 16-bit PCM)

Layout written (classification format of the challenge, with .wav instead of images):
  test-seti/siniflar.txt              class names in the model's output order
  test-seti/goruntuler/<class>/*.wav  one 4 s clip per file
  test-seti/kaynaklar.csv             provenance of every clip

    python training/build_test_set.py --processed ../Mech_board/dataset/processed/v1/test/raw \
        --us8k ../sound_datasets/urbansound8k --per-class 18
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TEAM, "src"))
from mechear.audio import fit_length, load_audio  # noqa: E402

US8K_TEST_FOLD = 10
SR, CLIP_S, SEED = 16000, 4.0, 2026


def safe(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "-", name.lower())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", required=True, help="dataset/processed/v1/test/raw of the MechEar project")
    ap.add_argument("--us8k", required=True, help="UrbanSound8K root (metadata/, audio/fold10/)")
    ap.add_argument("--per-class", type=int, default=18, help="extra UrbanSound8K fold-10 clips per class")
    ap.add_argument("--out", default=os.path.join(TEAM, "test-seti"))
    a = ap.parse_args()

    classes = json.load(open(os.path.join(TEAM, "model", "model_meta.json")))["classes"]
    root = os.path.join(a.out, "goruntuler")
    if os.path.isdir(root):
        shutil.rmtree(root)
    for c in classes:
        os.makedirs(os.path.join(root, c))
    rows, used = [], set()

    for f in sorted(os.listdir(a.processed)):
        if not f.endswith(".wav"):
            continue
        label, clip_id = f[:-4].split("__", 1)
        assert label in classes, f
        src = clip_id.split("_", 1)[0]
        name = safe(clip_id)
        shutil.copyfile(os.path.join(a.processed, f), os.path.join(root, label, name + ".wav"))
        used.add(clip_id)
        rows.append(dict(dosya=f"goruntuler/{label}/{name}.wav", sinif=label,
                         kaynak={"us8k": "UrbanSound8K fold 10", "esc50": "ESC-50 fold 5",
                                 "fleurs": "FLEURS test"}.get(src, src)))

    rng = np.random.default_rng(SEED)
    n = int(SR * CLIP_S)
    meta = list(csv.DictReader(open(os.path.join(a.us8k, "metadata", "UrbanSound8K.csv"))))
    for label in classes:
        cands = [r for r in meta if int(r["fold"]) == US8K_TEST_FOLD and r["class"] == label
                 and "us8k_" + r["slice_file_name"][:-4] not in used]
        if not cands:
            continue
        for i in rng.permutation(len(cands))[: a.per_class]:
            r = cands[i]
            x = load_audio(os.path.join(a.us8k, "audio", f"fold{US8K_TEST_FOLD}", r["slice_file_name"]), SR)
            if len(x) == 0 or float(np.abs(x).max()) == 0.0:
                continue
            name = safe("us8k_" + r["slice_file_name"][:-4])
            sf.write(os.path.join(root, label, name + ".wav"), fit_length(x, n), SR, subtype="PCM_16")
            rows.append(dict(dosya=f"goruntuler/{label}/{name}.wav", sinif=label, kaynak="UrbanSound8K fold 10"))

    with open(os.path.join(a.out, "siniflar.txt"), "w") as f:
        f.write("\n".join(classes) + "\n")
    rows.sort(key=lambda r: r["dosya"])
    with open(os.path.join(a.out, "kaynaklar.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dosya", "sinif", "kaynak"]); w.writeheader(); w.writerows(rows)
    counts = {c: sum(r["sinif"] == c for r in rows) for c in classes}
    print(f"{len(rows)} clips -> {a.out}\n{counts}")


if __name__ == "__main__":
    main()
