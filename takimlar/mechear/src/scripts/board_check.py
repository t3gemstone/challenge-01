#!/usr/bin/env python3
"""First checks on the board, no display needed.

    python3 scripts/board_check.py bench                      model latency on the CPU
    python3 scripts/board_check.py bench --engine tidl        the same through the accelerator
    python3 scripts/board_check.py devices                    list audio capture devices
    python3 scripts/board_check.py levels --seconds 5         record and print the level of every channel
                                                              (tap one microphone at a time to find the channel order)
    python3 scripts/board_check.py classify --wav clip.wav    classify one 16 kHz wav file
    python3 scripts/board_check.py record --seconds 10        record through the same path as the application,
                                                              check the real sample rate, save a wav to listen to
                                                              (play a 1000 Hz tone near the array during the test)
"""
import argparse
import os
import sys
import time

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mechear.engine import Classifier, level_dbfs, normalise_level  # noqa: E402


def load(cfg, engine):
    full = lambda p: p if os.path.isabs(p) else os.path.join(ROOT, p)
    tidl = {k: (full(v) if k == "artifacts_folder" else v) for k, v in (cfg["engine"].get("tidl_options") or {}).items()}
    c = Classifier(full(cfg["model"]), engine, cfg["engine"].get("threads", 2), tidl)
    print(f"provider in use: {c.provider}" + (f"   ({c.note})" if c.note else ""))
    return c


def record(cfg, a):
    """Records like MicSource does (callback + queue), then checks speed, drops and content."""
    import queue

    import soundfile as sf

    au = cfg["audio"]
    out_sr, ch = au["sample_rate"], au["channels"]
    sr = int(au.get("capture_rate") or out_sr)          # the rate the sound card is opened at
    block = int(sr * au["block_ms"] / 1000)
    q, status_events = queue.Queue(), []

    def callback(indata, frames, t, status):
        if status:
            status_events.append(str(status))
        q.put((time.monotonic(), indata.copy()))

    blocks, times = [], []
    if au.get("backend") == "arecord":
        from mechear.sources import ArecordStream

        print(f"device: {au['device']} through arecord   requested {ch} ch at {sr} Hz, {au.get('capture_format', 'S24_LE')}")
        stream = ArecordStream(au["device"], ch, sr, block, lambda b: callback(b, len(b), None, None), au.get("capture_format", "S24_LE"))
        stream.start()
        print(f"recording {a.seconds:.0f} s ...")
        start = time.monotonic()
        try:
            while time.monotonic() - start < a.seconds:
                t, b = q.get(timeout=3.0)
                times.append(t); blocks.append(b)
        finally:
            stream.stop()
    else:
        import sounddevice as sd

        info = sd.query_devices(au["device"], "input")
        print(f"device: {info['name']}   max input channels {info['max_input_channels']}   "
              f"default rate {info['default_samplerate']:.0f} Hz   requested {ch} ch at {sr} Hz")
        with sd.InputStream(device=au["device"], channels=ch, samplerate=sr, blocksize=block, dtype="float32", callback=callback) as stream:
            print(f"stream opened at {stream.samplerate:.0f} Hz; recording {a.seconds:.0f} s ...")
            start = time.monotonic()
            while time.monotonic() - start < a.seconds:
                t, b = q.get(timeout=3.0)
                times.append(t); blocks.append(b)
    x = np.concatenate(blocks)

    # speed: samples delivered per second of wall-clock time (first block excluded: start-up delay)
    n_after_first = len(x) - len(blocks[0])
    measured = n_after_first / (times[-1] - times[0]) if len(times) > 1 else float("nan")
    err = 100.0 * (measured / sr - 1.0)
    verdict = "OK" if abs(err) < 1.0 else "WRONG SPEED - the device does not deliver the requested rate"
    print(f"\nsamples received {len(x)} in {times[-1] - start:.2f} s   ->   measured rate {measured:.0f} Hz ({err:+.2f} %)   {verdict}")
    print(f"stream warnings (overflow = lost samples): {len(status_events)}" + (f"   e.g. {status_events[0]}" if status_events else ""))

    print(f"\nper channel (test tone {a.tone:.0f} Hz expected):")
    win = np.hanning(len(x))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    for c in range(x.shape[1]):
        v = x[:, c] - x[:, c].mean()
        spec = np.abs(np.fft.rfft(v * win))
        spec[freqs < 50] = 0
        peak = freqs[int(np.argmax(spec))]
        flag = ""
        if np.abs(v).max() < 1e-4:
            flag = "   SILENT - check wiring / L/R pin"
        elif np.abs(v).max() > 0.99:
            flag = "   CLIPPING"
        print(f"  ch {c}: level {level_dbfs(v):6.1f} dBFS   peak {np.abs(v).max():.3f}   DC {x[:, c].mean():+.4f}   strongest {peak:7.1f} Hz{flag}")
    print("  A tone that shows up at the wrong frequency means the rate is wrong: e.g. 1000 Hz read as 333 Hz -> the device runs at 48 kHz.")

    os.makedirs(a.out, exist_ok=True)
    stamp = time.strftime("rec_%Y%m%d_%H%M%S")
    path = os.path.join(a.out, stamp + ".wav")
    sf.write(path, x, sr, subtype="FLOAT")
    print(f"\nsaved {path}  ({x.shape[1]} channels, {len(x) / sr:.2f} s at {sr} Hz) - open it in Audacity and listen to each channel")
    if sr != out_sr:
        import soxr

        y = soxr.resample(np.ascontiguousarray(x, dtype=np.float32), sr, out_sr, quality="HQ")
        path16 = os.path.join(a.out, stamp + f"_{out_sr // 1000}k.wav")
        sf.write(path16, y, out_sr, subtype="FLOAT")
        print(f"saved {path16}  (resampled to {out_sr} Hz, what the model receives)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["bench", "devices", "levels", "classify", "record"])
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "live.yaml"))
    ap.add_argument("--engine", choices=["cpu", "tidl"], default="cpu")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--wav")
    ap.add_argument("--out", default=os.path.join(ROOT, "recordings"), help="record: folder for the wav file")
    ap.add_argument("--tone", type=float, default=1000.0, help="record: frequency of the test tone, Hz")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))

    if a.command == "devices":
        import sounddevice as sd
        print(sd.query_devices())

    elif a.command == "levels":
        import sounddevice as sd
        au = cfg["audio"]
        print(f"recording {a.seconds:.0f} s from device {au['device']!r}, {au['channels']} channel(s) at {au['sample_rate']} Hz ...")
        x = sd.rec(int(a.seconds * au["sample_rate"]), samplerate=au["sample_rate"], channels=au["channels"], device=au["device"], dtype="float32")
        sd.wait()
        for ch in range(x.shape[1]):
            v = x[:, ch] - x[:, ch].mean()
            print(f"  channel {ch}: level {level_dbfs(v):6.1f} dBFS   peak {np.abs(v).max():.3f}   DC offset {x[:, ch].mean():+.4f}")

    elif a.command == "bench":
        c = load(cfg, a.engine)
        wave = (0.05 * np.random.default_rng(0).standard_normal(c.n_samples)).astype(np.float32)
        c.predict(wave)                                           # warm-up
        f, n = zip(*[c.predict(wave)[2:] for _ in range(a.runs)])
        print(f"features: median {np.median(f):.1f} ms    network: median {np.median(n):.1f} ms, worst {np.max(n):.1f} ms    ({a.runs} runs)")

    elif a.command == "record":
        record(cfg, a)

    elif a.command == "classify":
        import soundfile as sf
        c = load(cfg, a.engine)
        x, sr = sf.read(a.wav, dtype="float32", always_2d=True)
        assert sr == c.cfg.sample_rate, f"{sr} Hz file, the model expects {c.cfg.sample_rate} Hz"
        mono = x.mean(axis=1)
        mono = np.pad(mono, (0, max(0, c.n_samples - len(mono))))[:c.n_samples]
        t = time.perf_counter()
        p = c.predict(normalise_level(mono))[0]
        print(f"{(time.perf_counter() - t) * 1e3:.0f} ms")
        for k in np.argsort(p)[::-1][:3]:
            print(f"  {c.classes[k]:<18}{100 * p[k]:5.1f}%")


if __name__ == "__main__":
    main()
