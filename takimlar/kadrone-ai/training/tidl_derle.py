"""Compile the foreground CNN with TI's x86 TIDL toolchain."""
import argparse
import os
import sys
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from ai_maske import prepare

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path,default=ROOT/'model/nesne-maske-tidl.onnx')
    p.add_argument('--bits', type=int, choices=(8, 16), default=8)
    p.add_argument('--firmware', default='11_00_00_00')
    args=p.parse_args()
    if "TIDLCompilationProvider" not in ort.get_available_providers() or not os.getenv("TIDL_TOOLS_PATH"):
        raise SystemExit("TI derleme ortamı ve TIDL_TOOLS_PATH gerekli.")
    args.out.mkdir(parents=True,exist_ok=False)
    opt=ort.SessionOptions()
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    cfg = {
        'tidl_tools_path': os.environ['TIDL_TOOLS_PATH'],
        'artifacts_folder': str(args.out.resolve()),
        'tensor_bits': args.bits,
        'debug_level': 1,
        'advanced_options:c7x_firmware_version': args.firmware,
        'advanced_options:calibration_frames': 16,
        'advanced_options:calibration_iterations': 3,
    }
    session=ort.InferenceSession(str(args.model),sess_options=opt,
                                providers=[('TIDLCompilationProvider',cfg),'CPUExecutionProvider'])
    # The TI ORT 1.15 fork reports TIDLExecutionProvider even during compilation.
    # Final binary validation below is still required.
    active = session.get_providers()
    print('Derleme oturumu sağlayıcıları:', active, flush=True)
    if not any(p in active for p in ('TIDLCompilationProvider', 'TIDLExecutionProvider')):
        raise SystemExit('Derleme sağlayıcısı yüklenemedi.')
    session.disable_fallback()
    r=np.random.default_rng(12367)
    for _ in range(16):
        bg=np.full((144,192,3),r.integers(115,205),np.uint8)
        f=bg.copy()
        for x in [45,140]:
            color=r.integers(15,245,3).tolist()
            cv2.circle(f,(x,70),int(r.integers(6,38)),color,-1)
        session.run(None,{'image':prepare(f,bg)})
    del session
    if not list(args.out.glob('*tidl_net*.bin')):raise SystemExit('Derlenmiş alt ağ bulunamadı. CPU sürümünü koruyun.')

if __name__=='__main__':main()
