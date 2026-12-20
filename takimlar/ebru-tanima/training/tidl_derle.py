#!/usr/bin/env python3
"""Ebru ONNX modelini TIDL icin derler (x86 Ubuntu PC'de, edgeai-tidl-tools 11_00_08_00, SOC=am67a).

Gerekenler: Python 3.10 + onnxruntime_tidl-1.15.0 wheel'i + tidl_tools (AM67A) klasoru.
    export TIDL_TOOLS_PATH=/yol/tidl_tools
    export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH
    python3 tidl_derle.py --model ebru_mobilenetv2.onnx --kalib kalib --cikti artifacts --bit 8

Kalibrasyon (calibration): 8-bit tamsayiya cevirirken (nicemleme / quantization) katman
degerlerinin araligini olcmek icin modele birkac ornek goruntu gosterilir.
"""
import argparse, os, shutil
import numpy as np
import onnxruntime as rt
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="ebru_mobilenetv2.onnx")
ap.add_argument("--kalib", default="kalib")
ap.add_argument("--cikti", default="artifacts")
ap.add_argument("--bit", type=int, default=8)
a = ap.parse_args()
NCHW = None

def oku(yol):
    im = np.asarray(Image.open(yol).convert("RGB").resize((256, 256)), dtype=np.uint8)
    k = im[16:240, 16:240].astype(np.float32)
    if NCHW:  # olcekleme modelin disinda: -1..1 ve kanal-once (N,C,H,W)
        return (k / 127.5 - 1.0).transpose(2, 0, 1)[None].copy()
    return k[None]

kare = sorted(os.path.join(a.kalib, f) for f in os.listdir(a.kalib))
shutil.rmtree(a.cikti, ignore_errors=True); os.makedirs(a.cikti)
tools = os.environ["TIDL_TOOLS_PATH"]
secenek = {
    "tidl_tools_path": tools,
    "artifacts_folder": a.cikti,
    "tensor_bits": a.bit,
    "accuracy_level": int(os.environ.get("ACC","1")),
    "debug_level": 0,
    "advanced_options:calibration_frames": len(kare),
    "advanced_options:calibration_iterations": 5,
    "advanced_options:add_data_convert_ops": 3,
    "advanced_options:c7x_firmware_version": "11_00_00_00",  # kartin SDK 11.0 yazilimiyla uyumlu
}
so = rt.SessionOptions(); so.log_severity_level = 3
s = rt.InferenceSession(a.model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                        provider_options=[secenek, {}], sess_options=so)
ad = s.get_inputs()[0].name
NCHW = s.get_inputs()[0].shape[1] == 3
for k in kare:                       # derleyici kalibrasyonu bu calistirmalarla yapar
    s.run(None, {ad: oku(k)})
print("Derleme bitti ->", a.cikti, os.listdir(a.cikti))
