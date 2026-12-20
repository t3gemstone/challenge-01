#!/usr/bin/env python3
"""Train MechEarNet on the cached dataset.

    python training/build_cache.py --cache-dir ~/mechear_cache      # once
    python training/train.py --config configs/train.yaml --name baseline
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from mechear.data import CachedClips, OnlineMixClips  # noqa: E402
from mechear.features import FeatureConfig  # noqa: E402
from mechear.metrics import macro_f1  # noqa: E402
from mechear.model import LogMel, MechEarNet, spec_augment  # noqa: E402


@torch.no_grad()
def predict(model, frontend, loader, device, amp):
    model.eval()
    ys, ps, idx = [], [], []
    for x, y, i in loader:
        feat = frontend(x.to(device, non_blocking=True))
        with torch.autocast(device.type, enabled=amp):
            logits = model(feat)
        ps.append(logits.argmax(1).cpu()); ys.append(y); idx.append(i)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(idx).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--name"); ap.add_argument("--cache-dir"); ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int); ap.add_argument("--lr", type=float); ap.add_argument("--num-workers", type=int)
    ap.add_argument("--train-noise-types", nargs="+", help="e.g. none drone tank")
    ap.add_argument("--mixing", choices=["online", "fixed"], help="online = new noise and SNR each draw; fixed = pre-mixed files")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="mixed precision (default: from config)")
    ap.add_argument("--no-augment", action="store_true", help="disable gain, shift and SpecAugment (debugging)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for k in ("name", "cache_dir", "epochs", "batch_size", "lr", "num_workers", "train_noise_types"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.amp is not None:
        cfg["amp"] = a.amp
    if a.mixing:
        cfg.setdefault("mixing", {})["mode"] = a.mixing
    if a.no_augment:
        cfg["augment"] = dict(gain_db=0.0, max_shift_s=0.0, spec_augment=False)
    cache = os.path.expanduser(cfg["cache_dir"])
    device = torch.device(a.device)
    amp = bool(cfg["amp"]) and device.type == "cuda"
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    run = os.path.join(cfg["run_dir"], cfg["name"]); os.makedirs(run, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(run, "config.yaml"), "w"), sort_keys=False)

    mix = cfg.get("mixing", {"mode": "fixed"})
    if mix["mode"] == "online":       # new noise segment and SNR every time a clip is drawn
        train = OnlineMixClips(cache, cfg["train_noise_types"], mix["p_clean"], tuple(mix["snr_range_db"]), mix["repeats"])
    else:                             # the pre-mixed overlay files
        train = CachedClips(cache, "train", cfg["train_noise_types"])
    val = CachedClips(cache, "val")
    classes, k = train.classes, len(train.classes)
    counts = np.bincount(train.labels, minlength=k)
    print(f"device={device}  amp={amp}  mixing={mix['mode']}  train={len(train)}  val={len(val)}  classes={k}")
    print("train clips per class:", dict(zip(classes, counts.tolist())))
    assert (counts > 0).all(), "a class has no training clips"

    kw = dict(num_workers=cfg["num_workers"], pin_memory=device.type == "cuda", persistent_workers=cfg["num_workers"] > 0)
    seed_worker = lambda _: np.random.seed(torch.initial_seed() % 2 ** 32)   # independent noise draws per worker
    train_dl = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, worker_init_fn=seed_worker, **kw)
    val_dl = DataLoader(val, batch_size=256, shuffle=False, **kw)

    fcfg = FeatureConfig(**cfg["features"])
    frontend = LogMel(fcfg).to(device)
    # normalisation statistics from a sample of training clips
    with torch.no_grad():
        sel = np.random.default_rng(cfg["seed"]).choice(len(train), size=min(2000, len(train)), replace=False)
        feats = torch.cat([frontend(torch.stack([train[int(i)][0] for i in sel[j : j + 100]]).to(device), normalise=False).flatten() for j in range(0, len(sel), 100)])
        frontend.mean.fill_(feats.mean().item()); frontend.std.fill_(feats.std().item())
    print(f"log-mel mean={frontend.mean.item():.3f} std={frontend.std.item():.3f}")

    model = MechEarNet(k, tuple(cfg["model"]["widths"]), cfg["model"]["dropout"]).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    w = (counts.sum() / (k * counts)) ** cfg["class_weight_power"]
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32, device=device), label_smoothing=cfg["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * len(train_dl), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=amp)
    aug = cfg["augment"]

    def save(path, epoch, f1):
        torch.save(dict(model=model.state_dict(), classes=classes, features=fcfg.to_dict(), mean=frontend.mean.item(),
                        std=frontend.std.item(), widths=list(cfg["model"]["widths"]), dropout=cfg["model"]["dropout"],
                        epoch=epoch, val_macro_f1=f1, config=cfg), path)

    best, log_path = -1.0, os.path.join(run, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_macro_f1", "val_acc", "val_acc_raw", "val_acc_overlay", "lr", "seconds"])
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); t0 = time.time(); tot = hit = 0; loss_sum = 0.0
        for x, y, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if aug["gain_db"]:
                x = x * (10 ** ((torch.rand(len(x), 1, device=device) * 2 - 1) * aug["gain_db"] / 20))
            if aug["max_shift_s"]:
                x = torch.roll(x, int((torch.rand(1).item() * 2 - 1) * aug["max_shift_s"] * fcfg.sample_rate), dims=1)
            feat = frontend(x)                                  # float32, no gradient
            if aug["spec_augment"]:
                feat = spec_augment(feat)
            with torch.autocast(device.type, enabled=amp):
                logits = model(feat)
            loss = loss_fn(logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError("loss is not finite; rerun with --no-amp and report the batch")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            loss_sum += loss.item() * len(y); tot += len(y); hit += (logits.argmax(1) == y).sum().item()
        yv, pv, iv = predict(model, frontend, val_dl, device, amp)
        f1 = macro_f1(yv, pv, k); acc = float((yv == pv).mean())
        raw = np.asarray([val.row(int(i))["condition"] == "raw" for i in iv])
        row = [epoch, loss_sum / tot, hit / tot, f1, acc, float((yv == pv)[raw].mean()), float((yv == pv)[~raw].mean()), sched.get_last_lr()[0], time.time() - t0]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([f"{v:.5f}" if isinstance(v, float) else v for v in row])
        flag = ""
        if f1 > best:
            best = f1; save(os.path.join(run, "best.pt"), epoch, f1); flag = "  *"
        print(f"epoch {epoch:3d}  loss {row[1]:.3f}  train acc {row[2]:.3f}  val F1 {f1:.3f}  val acc {acc:.3f} (raw {row[5]:.3f} / overlay {row[6]:.3f})  {row[8]:.0f}s{flag}")
    save(os.path.join(run, "last.pt"), cfg["epochs"], f1)
    json.dump({"best_val_macro_f1": best}, open(os.path.join(run, "summary.json"), "w"))
    print(f"best val macro-F1 {best:.4f}  ->  {os.path.join(run, 'best.pt')}")


if __name__ == "__main__":
    main()
