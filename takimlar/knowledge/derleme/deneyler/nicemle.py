"""TIDL nicemleme deneyi (edgeai-tidl-tools 11_00_06_00 ortamında; derleme/Dockerfile ya da aynı paketler).
derleme/derle.py ile aynı temel ayarlar + JSON ile ek seçenekler. Çalışma dizininde: model ONNX,
kalibrasyon_v6.npy (derleme/kalibrasyon_hazirla.py) ve kontrol_kalv6.npz (kontrol_hazirla.py).
  python3 nicemle.py float                                   float32 CPU referansı (bir kez)
  python3 nicemle.py derle   --ad D1 --bit 8 --kare 20 --tur 10 [--ayar '{...}'] [--model x.onnx]
  python3 nicemle.py dogrula --ad D1 [--model x.onnx]        PC emülasyonu: kalibrasyon 64 + kontrol 1.035 pencere
Çıktı: <ad>/ (artifacts), <ad>.json (seçenekler), <ad>_p.npz (pencere olasılıkları). Ayarlar: README.md."""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as rt

KAL = np.load("kalibrasyon_v6.npy").astype(np.float32)
KON = np.load("kontrol_kalv6.npz")["x"].astype(np.float32)


def softmax_drone(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def calistir(s, X):
    return np.concatenate([s.run(None, {"mel": X[i:i + 1]})[0] for i in range(len(X))])


def oturum(saglayici, sec):
    so = rt.SessionOptions()
    so.log_severity_level = 3
    return rt.InferenceSession(MODEL, providers=[saglayici, "CPUExecutionProvider"],
                               provider_options=[sec, {}], sess_options=so)


ap = argparse.ArgumentParser()
ap.add_argument("asama", choices=["derle", "dogrula", "float"])
ap.add_argument("--ad")
ap.add_argument("--bit", type=int, default=8)
ap.add_argument("--kare", type=int, default=32)
ap.add_argument("--tur", type=int, default=5)
ap.add_argument("--ayar", default="{}")
ap.add_argument("--model", default="v6_mn10_son.onnx")
a = ap.parse_args()
MODEL = a.model
import onnx  # noqa: E402
if [d.dim_value for d in onnx.load(MODEL).graph.input[0].type.tensor_type.shape.dim][2] == 51:
    KAL = np.ascontiguousarray(KAL.transpose(0, 1, 3, 2))  # transpoze model: (1, 1, 51, 128)
    KON = np.ascontiguousarray(KON.transpose(0, 1, 3, 2))
araclar = os.environ["TIDL_TOOLS_PATH"]

if a.asama == "float":
    s = rt.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    np.savez("float_p.npz", kal=softmax_drone(calistir(s, KAL)), kon=softmax_drone(calistir(s, KON)))
    raise SystemExit

cikti = Path(a.ad)
if a.asama == "derle":
    if cikti.exists():
        shutil.rmtree(cikti)
    cikti.mkdir()
    n = min(a.kare, len(KAL))
    sec = {"tidl_tools_path": araclar, "artifacts_folder": str(cikti), "platform": "J7", "version": "7.2",
           "tensor_bits": a.bit, "debug_level": 0, "max_num_subgraphs": 16, "deny_list": "",
           "accuracy_level": 1, "advanced_options:calibration_frames": n,
           "advanced_options:calibration_iterations": a.tur, "advanced_options:add_data_convert_ops": 3}
    sec.update(json.loads(a.ayar))
    Path(f"{a.ad}.json").write_text(json.dumps({k: v for k, v in sec.items() if k != "tidl_tools_path"}, indent=1))
    t0 = time.time()
    s = oturum("TIDLCompilationProvider", sec)
    for i in range(n):
        s.run(None, {"mel": KAL[i:i + 1]})
    print(f"derleme {time.time() - t0:.0f} s")
    raise SystemExit

t0 = time.time()
s = oturum("TIDLExecutionProvider", {"tidl_tools_path": araclar, "artifacts_folder": str(cikti)})
assert cikti.is_dir() and "TIDLExecutionProvider" in s.get_providers(), "TIDL acilmadi"
kal = softmax_drone(calistir(s, KAL))
kon = softmax_drone(calistir(s, KON))
np.savez(f"{a.ad}_p.npz", kal=kal, kon=kon)
print(f"emulasyon {time.time() - t0:.0f} s")
