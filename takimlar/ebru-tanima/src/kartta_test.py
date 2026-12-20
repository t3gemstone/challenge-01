#!/usr/bin/env python3
"""Ebru modelini O1 kartinda test goruntuleriyle calistirir (kamera gerekmez).

Kullanim (kartta, root olarak):
    sudo su
    source /opt/t3-edgeai-env
    python3 kartta_test.py --klasor test_gorseller                       # CPU
    python3 kartta_test.py --klasor test_gorseller --tidl artifacts      # TIDL hizlandirici

On isleme egitimle ayni: 256x256'ya boyutlandir -> ortadan 224x224 kes.
ebru_nchw.onnx: girdi -1..1, (1,3,224,224). Eski ebru_mobilenetv2.onnx: 0-255, (1,224,224,3).
"""
import argparse, os, sys, time
import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="ebru_nchw.onnx")
ap.add_argument("--siniflar", default="siniflar.txt")
ap.add_argument("--klasor", default="test_gorseller")
ap.add_argument("--tidl", default=None, help="TIDL artifacts klasoru (yoksa CPU)")
a = ap.parse_args()

SINIFLAR = [s.strip() for s in open(a.siniflar, encoding="utf-8") if s.strip()]

def goruntu_oku(yol):
    """Goruntuyu RGB uint8 olarak oku (PIL yoksa OpenCV dene)."""
    try:
        from PIL import Image
        return np.asarray(Image.open(yol).convert("RGB").resize((256, 256)), dtype=np.uint8)
    except ImportError:
        import cv2
        im = cv2.imread(yol)
        return cv2.cvtColor(cv2.resize(im, (256, 256)), cv2.COLOR_BGR2RGB)

NCHW = False  # model girisine gore asagida ayarlanir

def on_isle(rgb256):
    k = rgb256[16:240, 16:240, :].astype(np.float32)  # ortadan 224x224
    if NCHW:  # TIDL modeli: -1..1 olcekli, kanal-once (1,3,224,224)
        return (k / 127.5 - 1.0).transpose(2, 0, 1)[None].copy()
    return k[None, ...]                               # (1,224,224,3), 0-255

# Calistirma saglayicisi (Execution Provider): modeli hangi donanimin calistiracagini secer
if a.tidl:
    saglayicilar = ["TIDLExecutionProvider", "CPUExecutionProvider"]
    secenekler = [{"artifacts_folder": a.tidl, "debug_level": 0}, {}]
    oturum = ort.InferenceSession(a.model, providers=saglayicilar, provider_options=secenekler)
else:
    oturum = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
print("Kullanilabilir saglayicilar:", ort.get_available_providers())
print("Kullanilan saglayicilar   :", oturum.get_providers())
giris_adi = oturum.get_inputs()[0].name
NCHW = oturum.get_inputs()[0].shape[1] == 3

dosyalar = sorted(f for f in os.listdir(a.klasor)
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
if not dosyalar:
    sys.exit(f"'{a.klasor}' klasorunde goruntu yok.")

# Isinma (warm-up): ilk calistirma yavas olur, sureye katmiyoruz
oturum.run(None, {giris_adi: on_isle(goruntu_oku(os.path.join(a.klasor, dosyalar[0])))})

sureler = []
for f in dosyalar:
    x = on_isle(goruntu_oku(os.path.join(a.klasor, f)))
    t0 = time.perf_counter()
    olas = oturum.run(None, {giris_adi: x})[0][0]
    sureler.append((time.perf_counter() - t0) * 1000)
    i = int(np.argmax(olas))
    print(f"{f[:45]:45s} -> {SINIFLAR[i]:14s} %{olas[i]*100:5.1f}   {sureler[-1]:6.1f} ms")

print(f"\nOrtalama cikarim suresi: {np.mean(sureler):.1f} ms  (~{1000/np.mean(sureler):.0f} FPS)")
