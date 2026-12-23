"""O1 SDK ortamı ve ONNX modelleri için tanılama."""
import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ortam(path):
    try:
        import cv2
        import numpy as np
        import onnxruntime as ort
    except (ImportError, OSError) as e:
        raise SystemExit(f"Kartın Python ortamı eksik veya uyumsuz. docs/O1.md dosyasını inceleyin. {e}")
    from ai_maske import Segmenter
    cv2.setNumThreads(2)
    sdk = subprocess.run(["dpkg-query", "-W", "-f=${Version}", "t3-gem-o1-edgeai"],
                         capture_output=True, text=True).stdout.strip()
    cfg = Path("/boot/uEnv.txt")
    overlay = "okunamadı"
    if os.access(cfg, os.R_OK):
        overlay = any("k3-am67a-t3-gem-o1-edgeai-apps.dtbo" in line.split("#")[0].split("=",1)[-1].split()
                      for line in cfg.read_text(errors="replace").splitlines()
                      if line.strip().startswith("overlays="))
    info = dict(mimari=platform.machine(), sistem=platform.freedesktop_os_release().get("PRETTY_NAME"),
                python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
                onnxruntime=ort.__version__, saglayicilar=ort.get_available_providers(),
                sdk_paket=sdk or "bulunamadı", ortam=Path("/opt/t3-edgeai-env").is_file(),
                overlay_ayari=overlay)
    print(json.dumps(info,ensure_ascii=False,indent=2))
    if not (info["mimari"] in ("aarch64","arm64") and "22.04" in info["sistem"] and
            re.match(r"^(?:\d+:)?11[._]0",sdk) and overlay is True and info["ortam"] and
            "TIDLExecutionProvider" in info["saglayicilar"]):
        print("UYARI • O1 referans koşullarının tümü görülmedi. CPU testi yapılabilir. docs/O1.md")
    model = ROOT/"model"
    seg = Segmenter(model/"nesne-maske.onnx")
    bg = np.full((480,640,3),160,np.uint8)
    scene = bg.copy()
    cv2.circle(scene,(320,240),80,(42,42,42),-1)
    mask = seg.logits(scene,bg)
    edge = seg.edge.offsets(np.eye(10,dtype=np.float32))
    if (mask.shape != (144,192) or edge.shape != (10,) or
            not np.isfinite(mask).all() or not np.isfinite(edge).all()):
        raise SystemExit("ONNX çıkış boyutu veya değeri geçersiz.")
    info.update(maske=seg.session.get_providers(), kenar=seg.edge.net.get_providers(),
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in model.glob("*.onnx")})
    path.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    print("İki ağın deneme çıkarımı başarılı •",seg.backend,"•",path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rapor", type=Path, required=True)
    test_ortam(parser.parse_args().rapor)
