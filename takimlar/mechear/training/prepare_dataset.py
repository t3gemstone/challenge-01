#!/usr/bin/env python3
"""Build the MechEar train/val/test dataset.

Every source clip is written once as-is ("raw") and again with platform noise overlaid
("overlay") for each noise type (drone, tank). metadata.csv states, for every file, whether
it is raw or an overlay, which noise recording was used and at which SNR.

Usage (from the project root):
    python training/prepare_dataset.py --config configs/dataset.yaml

The script is deterministic and resumable: existing files are skipped.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from mechear.audio import fit_length, load_audio, mix_at_snr  # noqa: E402

AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
CFG: dict = {}
ROOT = "."


def rng_for(*keys) -> np.random.Generator:
    h = hashlib.sha256("|".join(str(k) for k in keys).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# --------------------------------------------------------------------------- clips
def collect_clips(cfg: dict) -> list[dict]:
    """Return one entry per source clip: path, split, label, provenance."""
    lookup = defaultdict(dict)
    for label, srcs in cfg["classes"].items():
        for ds, names in srcs.items():
            for n in names:
                lookup[ds][n] = label
    clips = []

    s = cfg["sources"]["us8k"]
    fold_split = {f: sp for sp, fs in s["folds"].items() for f in fs}
    with open(os.path.join(ROOT, s["root"], "metadata", "UrbanSound8K.csv"), newline="") as f:
        for r in csv.DictReader(f):
            fold = int(r["fold"])
            if r["class"] in lookup["us8k"] and fold in fold_split:
                clips.append(dict(
                    id="us8k_" + os.path.splitext(r["slice_file_name"])[0],
                    path=f'{s["root"]}/audio/fold{fold}/{r["slice_file_name"]}',
                    split=fold_split[fold], label=lookup["us8k"][r["class"]],
                    source_dataset="UrbanSound8K", source_label=r["class"], source_fold=fold))

    s = cfg["sources"]["esc50"]
    fold_split = {f: sp for sp, fs in s["folds"].items() for f in fs}
    with open(os.path.join(ROOT, s["root"], "meta", "esc50.csv"), newline="") as f:
        for r in csv.DictReader(f):
            fold = int(r["fold"])
            if r["category"] in lookup["esc50"] and fold in fold_split:
                clips.append(dict(
                    id="esc50_" + os.path.splitext(r["filename"])[0],
                    path=f'{s["root"]}/audio/{r["filename"]}',
                    split=fold_split[fold], label=lookup["esc50"][r["category"]],
                    source_dataset="ESC-50", source_label=r["category"], source_fold=fold))
    s = cfg["sources"].get("librispeech")
    if s and "speech" in lookup["librispeech"]:
        # Speaker-disjoint splits; a fixed number of utterances per speaker, chosen with the config seed.
        for split, spec in s["splits"].items():
            base = os.path.join(ROOT, s["root"], spec["subset"])
            speakers = sorted(os.listdir(base), key=int)
            half = len(speakers) // 2
            speakers = {"all": speakers, "first_half": speakers[:half], "second_half": speakers[half:]}[spec.get("speakers", "all")]
            for spk in speakers:
                utts = sorted(os.path.join(d, f) for d, _, fs in os.walk(os.path.join(base, spk)) for f in fs if f.endswith(".flac"))
                order = rng_for(cfg["seed"], "librispeech", spk).permutation(len(utts))
                taken = 0
                for i in order:
                    if taken == s["clips_per_speaker"][split]:
                        break
                    if sf.info(utts[i]).duration < s.get("min_seconds", 0):
                        continue
                    rel = os.path.relpath(utts[i], ROOT).replace(os.sep, "/")
                    clips.append(dict(
                        id="ls_" + os.path.splitext(os.path.basename(rel))[0], path=rel, split=split,
                        label=lookup["librispeech"]["speech"], source_dataset="LibriSpeech",
                        source_label="speech", source_fold=f"{spec['subset']}/spk{spk}"))
                    taken += 1
    clips += collect_fleurs(cfg, lookup["fleurs"])
    return sorted(clips, key=lambda c: c["id"])


def collect_fleurs(cfg: dict, lookup: dict) -> list[dict]:
    """FLEURS speech (one language code per class entry). Uses the official train/dev/test splits and
    picks a fixed, gender-balanced number of utterances per language from the .tsv files, so the
    selection does not depend on which audio files happen to be extracted."""
    s = cfg["sources"].get("fleurs")
    if not s or not lookup:
        return []
    out, min_n = [], int(s.get("min_seconds", 0) * 16000)
    for lang, label in sorted(lookup.items()):
        for split, n_want in s["clips"].items():
            sub = s["splits"][split]
            by_gender = defaultdict(list)
            with open(os.path.join(ROOT, s["root"], lang, f"{sub}.tsv"), encoding="utf-8") as f:
                for line in f:
                    r = line.rstrip("\n").split("\t")
                    if int(r[5]) >= min_n:
                        by_gender[r[6]].append(r[1])
            rng = rng_for(cfg["seed"], "fleurs", lang, split)
            pools = {g: [sorted(v)[i] for i in rng.permutation(len(v))] for g, v in sorted(by_gender.items())}
            picked = []
            while len(picked) < n_want and any(pools.values()):       # round-robin over genders
                for g in list(pools):
                    if pools[g] and len(picked) < n_want:
                        picked.append(pools[g].pop())
            for fn in picked:
                out.append(dict(
                    id=f"fleurs_{lang}_{os.path.splitext(fn)[0]}", path=f'{s["root"]}/{lang}/audio/{sub}/{fn}',
                    split=split, label=label, source_dataset="FLEURS", source_label=lang, source_fold=sub))
    return out


def extract_fleurs(cfg: dict, clips: list[dict]) -> None:
    """Extract only the selected FLEURS utterances from the downloaded .tar.gz archives (if missing)."""
    import tarfile
    need = defaultdict(set)
    for c in clips:
        if c["source_dataset"] == "FLEURS" and not os.path.exists(os.path.join(ROOT, c["path"])):
            d, fn = os.path.split(c["path"]); need[d].add(fn)
    for d, names in sorted(need.items()):
        archive = os.path.join(ROOT, d + ".tar.gz")
        print(f"extracting {len(names)} files from {archive}", flush=True)
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
        with tarfile.open(archive, "r|gz") as tf:
            for m in tf:
                fn = os.path.basename(m.name)
                if m.isfile() and fn in names:
                    with open(os.path.join(ROOT, d, fn + ".part"), "wb") as o:
                        o.write(tf.extractfile(m).read())
                    os.replace(os.path.join(ROOT, d, fn + ".part"), os.path.join(ROOT, d, fn))
                    names.discard(fn)
                    if not names:
                        break


# --------------------------------------------------------------------------- noise
def split_of(name: str, rules: dict) -> str:
    for sp in ("test", "val"):
        if any(k in name for k in rules.get(sp, [])):
            return sp
    return "train"


def standardise(path: str, sr: int) -> str:
    """Return a 16 kHz WAV for `path` (converted once into a sibling `_wav16k` folder if needed)."""
    full = os.path.join(ROOT, path)
    try:
        if sf.info(full).samplerate == sr and full.lower().endswith(".wav"):
            return path
    except Exception:
        pass
    out = os.path.join(os.path.dirname(path), "_wav16k", os.path.splitext(os.path.basename(path))[0] + ".wav")
    if not os.path.exists(os.path.join(ROOT, out)):
        os.makedirs(os.path.dirname(os.path.join(ROOT, out)), exist_ok=True)
        sf.write(os.path.join(ROOT, out), load_audio(full, sr), sr, subtype="PCM_16")
    return out


def collect_noise(cfg: dict) -> dict:
    """noise[type][split] -> list of usable intervals (path, start_s, end_s, channels, recording)."""
    sr, clip = cfg["sample_rate"], cfg["clip_seconds"]
    pools = {}
    for ntype, n in cfg["noise"].items():
        roots = n.get("roots") or [n["root"]]
        segs = defaultdict(list)
        if n.get("segments_csv"):
            base = os.path.dirname(n["segments_csv"])
            with open(os.path.join(ROOT, n["segments_csv"]), newline="") as f:
                for r in csv.DictReader(f):
                    segs[f'{base}/{r["path"]}'].append((float(r["start_sec"]), float(r["end_sec"])))
        pool = defaultdict(list)
        for root in roots:
            for d, dirs, files in os.walk(os.path.join(ROOT, root)):
                dirs[:] = sorted(x for x in dirs if not x.startswith("_"))
                for fn in sorted(files):
                    if not fn.lower().endswith(AUDIO_EXT) or any(k in fn for k in n.get("exclude", [])):
                        continue
                    rel = os.path.relpath(os.path.join(d, fn), ROOT).replace(os.sep, "/")
                    std = standardise(rel, sr)
                    info = sf.info(os.path.join(ROOT, std))
                    for a, b in segs.get(rel) or [(0.0, info.duration)]:
                        b = min(b, info.duration)
                        if b - a >= clip:
                            pool[split_of(fn, n.get("split_by_name", {}))].append(
                                dict(path=std, start=a, end=b, channels=info.channels, recording=rel))
        pools[ntype] = dict(pool)
    return pools


def pick_noise(pool: list[dict], rng: np.random.Generator, clip_s: float) -> dict:
    w = np.array([p["end"] - p["start"] for p in pool])
    p = pool[int(rng.choice(len(pool), p=w / w.sum()))]
    start = float(rng.uniform(p["start"], p["end"] - clip_s))
    return dict(path=p["path"], recording=p["recording"], start=round(start, 3), channel=int(rng.integers(p["channels"])))


# --------------------------------------------------------------------------- plan
def build_plan(cfg: dict, clips: list[dict], noise: dict) -> list[dict]:
    """One row per output file. Fully determined by the config (seed) and the clip id."""
    rows, clip_s = [], cfg["clip_seconds"]
    out_root = f'{cfg["output_dir"]}/{cfg["name"]}'
    for c in clips:
        base = dict(split=c["split"], label=c["label"], clip_id=c["id"], source_dataset=c["source_dataset"],
                    source_file=c["path"], source_label=c["source_label"], source_fold=c["source_fold"])
        rows.append(dict(base, file=f'{out_root}/{c["split"]}/raw/{c["id"]}__raw.wav', condition="raw",
                         noise_type="none", snr_db="", noise_file="", noise_start_sec="", noise_channel=""))
        ov = cfg["overlay"][c["split"]]
        for ntype in cfg["noise"]:
            rng = rng_for(cfg["seed"], c["id"], ntype)
            if "snr_grid_db" in ov:
                snrs = [float(s) for s in ov["snr_grid_db"]]
            else:
                lo, hi = ov["snr_range_db"]
                snrs = [round(float(rng.uniform(lo, hi)), 1) for _ in range(ov["mixes_per_noise"])]
            for k, snr in enumerate(snrs):
                nz = pick_noise(noise[ntype][c["split"]], rng, clip_s)
                tag = f'snr{"m" if snr < 0 else "p"}{abs(snr):04.1f}'.replace(".", "d")
                suffix = "" if "snr_grid_db" in ov or len(snrs) == 1 else f"_{k}"
                rows.append(dict(base, file=f'{out_root}/{c["split"]}/overlay_{ntype}/{c["id"]}__{ntype}_{tag}{suffix}.wav',
                                 condition="overlay", noise_type=ntype, snr_db=snr, noise_file=nz["recording"],
                                 noise_start_sec=nz["start"], noise_channel=nz["channel"], _noise_path=nz["path"]))
    return rows


# --------------------------------------------------------------------------- render
def render_clip(job):
    clip, rows = job
    sr, n = CFG["sample_rate"], int(CFG["sample_rate"] * CFG["clip_seconds"])
    todo = [r for r in rows if not os.path.exists(os.path.join(ROOT, r["file"]))]
    if not todo:
        return 0, None
    try:
        x = load_audio(os.path.join(ROOT, clip["path"]), sr)
        if len(x) == 0 or float(np.abs(x).max()) == 0.0:
            return 0, f'{clip["id"]}: silent or empty'
        offset = None
        if clip["split"] == "train" and len(x) < n:
            offset = int(rng_for(CFG["seed"], clip["id"], "offset").integers(n - len(x) + 1))
        x = fit_length(x, n, offset)
        for r in todo:
            if r["condition"] == "raw":
                y = x
            else:
                nz, sr_n = sf.read(os.path.join(ROOT, r["_noise_path"]), start=int(r["noise_start_sec"] * sr),
                                   frames=n, dtype="float32", always_2d=True)
                assert sr_n == sr and len(nz) == n, "noise segment mismatch"
                y, _, _ = mix_at_snr(x, nz[:, r["noise_channel"]], float(r["snr_db"]), sr)
            out = os.path.join(ROOT, r["file"])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            sf.write(out + ".part", y, sr, subtype="PCM_16", format="WAV")
            os.replace(out + ".part", out)
        return len(todo), None
    except Exception as e:  # keep going; report at the end
        return 0, f'{clip["id"]}: {type(e).__name__}: {e}'


def main():
    global CFG, ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--root", default=".", help="project root")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--time-budget", type=float, default=0, help="stop after N seconds (0 = no limit); rerun to resume")
    ap.add_argument("--extract-fleurs", action="store_true", help="extract the selected FLEURS files from the archives, then exit")
    ap.add_argument("--plan-only", action="store_true", help="write metadata/summary without rendering audio")
    a = ap.parse_args()
    ROOT = a.root
    with open(os.path.join(ROOT, a.config)) as f:
        CFG = yaml.safe_load(f)
    out_root = os.path.join(ROOT, CFG["output_dir"], CFG["name"])
    os.makedirs(out_root, exist_ok=True)

    clips = collect_clips(CFG)
    if a.extract_fleurs:
        extract_fleurs(CFG, clips)
        return
    noise = collect_noise(CFG)
    for ntype, pool in noise.items():
        for sp in ("train", "val", "test"):
            assert pool.get(sp), f"no usable {ntype} noise for split '{sp}'"
    plan = build_plan(CFG, clips, noise)

    classes = sorted(CFG["classes"])
    cols = ["file", "split", "condition", "noise_type", "snr_db", "label", "label_id", "clip_id", "source_dataset",
            "source_file", "source_label", "source_fold", "noise_file", "noise_start_sec", "noise_channel"]
    with open(os.path.join(out_root, "metadata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in plan:
            w.writerow(dict(r, label_id=classes.index(r["label"])))
    with open(os.path.join(out_root, "classes.json"), "w") as f:
        json.dump(classes, f, indent=2)
    summary = dict(
        files=dict(Counter(f'{r["split"]}/{r["condition"]}' + (f'_{r["noise_type"]}' if r["condition"] == "overlay" else "") for r in plan)),
        clips_per_class={sp: dict(sorted(Counter(c["label"] for c in clips if c["split"] == sp).items())) for sp in ("train", "val", "test")},
        noise_minutes={nt: {sp: round(sum(p["end"] - p["start"] for p in pool[sp]) / 60, 1) for sp in pool} for nt, pool in noise.items()},
        noise_recordings={nt: {sp: sorted({p["recording"] for p in pool[sp]}) for sp in pool} for nt, pool in noise.items()},
    )
    with open(os.path.join(out_root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("files", "noise_minutes")}, indent=1))
    if a.plan_only:
        return

    by_clip = defaultdict(list)
    for r in plan:
        by_clip[r["clip_id"]].append(r)
    jobs = [(c, by_clip[c["id"]]) for c in clips]
    t0, done, errors = time.time(), 0, []
    with Pool(a.workers) as pool:
        for i, (k, err) in enumerate(pool.imap_unordered(render_clip, jobs, chunksize=8), 1):
            done += k
            if err:
                errors.append(err)
            if a.time_budget and time.time() - t0 > a.time_budget:
                pool.terminate()
                print(f"time budget reached after {i}/{len(jobs)} clips ({done} files written); rerun to resume")
                sys.exit(3)
    missing = sum(not os.path.exists(os.path.join(ROOT, r["file"])) for r in plan)
    print(f"done: {done} files written this run, {len(plan) - missing}/{len(plan)} present, {len(errors)} errors")
    for e in errors[:20]:
        print("  ", e)


if __name__ == "__main__":
    main()
