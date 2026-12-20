#!/usr/bin/env python3
"""Pack the prepared clips into one int16 array per split so training does not open 38k files.

    python training/build_cache.py --cache-dir ~/mechear_cache

Tip (WSL): keep the cache on the Linux filesystem (e.g. ~/mechear_cache), not under /mnt/d.
The script is resumable.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import yaml  # noqa: E402

from mechear.data import cache_paths, noise_paths, read_metadata  # noqa: E402


def build_noise(a, cache):
    """Concatenate the TRAIN noise segments of each noise type (one channel per recording)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import prepare_dataset as prep
    cfg = yaml.safe_load(open(os.path.join(a.root, a.dataset_config)))
    prep.ROOT, prep.CFG = a.root, cfg
    rng = np.random.default_rng(cfg["seed"])
    for ntype, pool in prep.collect_noise(cfg).items():
        chunks, bounds, total = [], [], 0
        for p in pool.get("train", []):
            if a.noise_max_minutes and total >= a.noise_max_minutes * 60 * 16000:
                break
            x, sr = sf.read(os.path.join(a.root, p["path"]), start=int(p["start"] * 16000), stop=int(p["end"] * 16000), dtype="int16", always_2d=True)
            assert sr == 16000, p["path"]
            x = x[:, int(rng.integers(x.shape[1]))]
            chunks.append(x); bounds.append((total, len(x))); total += len(x)
            print(f"\rnoise {ntype}: {total / 16000 / 60:.1f} min", end="", flush=True)
        wav_path, b_path = noise_paths(cache, ntype)
        np.save(wav_path, np.concatenate(chunks)); np.save(b_path, np.asarray(bounds, dtype=np.int64))
        print(f"\nnoise {ntype}: {len(bounds)} segments, {total / 16000 / 60:.1f} min -> {wav_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="project root")
    ap.add_argument("--dataset", default="dataset/processed/v1")
    ap.add_argument("--cache-dir", default="dataset/processed/v1/cache")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows per split (smoke tests)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--skip-noise", action="store_true", help="do not build the noise pools used for on-the-fly mixing")
    ap.add_argument("--noise-max-minutes", type=float, default=0, help="cap per noise type (smoke tests)")
    a = ap.parse_args()
    cache = os.path.expanduser(a.cache_dir)
    os.makedirs(cache, exist_ok=True)
    meta = read_metadata(os.path.join(a.root, a.dataset, "metadata.csv"))
    shutil.copy(os.path.join(a.root, a.dataset, "classes.json"), os.path.join(cache, "classes.json"))

    def load(path):
        x, sr = sf.read(os.path.join(a.root, path), dtype="int16")
        assert sr == 16000 and x.ndim == 1, path
        return x

    if not a.skip_noise:
        build_noise(a, cache)

    for split in a.splits:
        rows = [r for r in meta if r["split"] == split]
        if a.limit:
            rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
        wav_path, csv_path = cache_paths(cache, split)
        n = len(load(rows[0]["file"]))
        state_path = wav_path + ".progress.json"
        done = 0
        if os.path.exists(wav_path) and os.path.exists(state_path):
            st = json.load(open(state_path))
            if st.get("rows") == len(rows):
                done = st["done"]
        mode = "r+" if done else "w+"
        arr = np.lib.format.open_memmap(wav_path, mode=mode, dtype=np.int16, shape=(len(rows), n))
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            for start in range(done, len(rows), 512):
                chunk = rows[start : start + 512]
                for k, x in enumerate(ex.map(load, [r["file"] for r in chunk])):
                    arr[start + k] = x
                arr.flush()
                json.dump({"rows": len(rows), "done": start + len(chunk)}, open(state_path, "w"))
                print(f"\r{split}: {start + len(chunk)}/{len(rows)}  ({time.time() - t0:.0f}s)", end="", flush=True)
        os.remove(state_path) if os.path.exists(state_path) else None
        print(f"\n{split}: {len(rows)} clips -> {wav_path} ({arr.nbytes / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
