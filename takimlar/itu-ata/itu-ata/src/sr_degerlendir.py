"""
Super cozunurluk (QuickSR x2) degerlendirmesi: test-seti/sr/ uzerinde PSNR (model ve bicubic) ve hiz.
Yalnizca numpy + onnxruntime (referans ortamda hazir). Bicubic burada numpy ile hesaplanir (Keys, a=-0.5).
"""
import glob, os, time
import numpy as np

_A = -0.5


def _w(x):
    x = abs(x)
    if x <= 1:
        return (_A + 2) * x ** 3 - (_A + 3) * x ** 2 + 1
    if x < 2:
        return _A * x ** 3 - 5 * _A * x ** 2 + 8 * _A * x - 4 * _A
    return 0.0


# x2 buyutmede cikis pikselinin kaynaga uzakligi hep +-0.25: sabit 4 dokunuslu filtreler
_CIFT = np.array([_w(1.75), _w(0.75), _w(0.25), _w(1.25)])   # kaynak i-2..i+1
_TEK = np.array([_w(1.25), _w(0.25), _w(0.75), _w(1.75)])    # kaynak i-1..i+2


def _x2_eksen(a, eksen):
    a = np.moveaxis(a, eksen, 0).astype(np.float32)
    n = a.shape[0]
    p = np.concatenate([a[:1], a[:1], a, a[-1:], a[-1:]], 0)          # kenar tekrari (2 piksel)
    cift = sum(_CIFT[k] * p[k:k + n] for k in range(4))                # i-2..i+1 -> p[i..i+3]
    tek = sum(_TEK[k] * p[k + 1:k + 1 + n] for k in range(4))          # i-1..i+2 -> p[i+1..i+4]
    out = np.empty((2 * n,) + a.shape[1:], np.float32)
    out[0::2] = cift; out[1::2] = tek
    return np.moveaxis(out, 0, eksen)


def bicubic_x2(img):
    """(H, W, 3) uint8/float -> (2H, 2W, 3) float, 0-255."""
    return _x2_eksen(_x2_eksen(img, 0), 1)


def psnr(a, b):
    mse = np.mean((np.clip(a, 0, 255).astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-10))


def oturum(model, artifacts):
    import onnxruntime as ort
    if os.path.isdir(artifacts) and "TIDLExecutionProvider" in ort.get_available_providers():
        try:
            s = ort.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                     provider_options=[{"artifacts_folder": artifacts}, {}])
            if s.get_providers()[0] == "TIDLExecutionProvider":
                return s, 1
        except Exception:
            pass
    return ort.InferenceSession(model, providers=["CPUExecutionProvider"]), 0


def degerlendir(test_dizin, model, artifacts):
    dosyalar = sorted(glob.glob(os.path.join(test_dizin, "*.npz")))
    if not dosyalar:
        return None
    import onnxruntime as ort
    s, tidl = oturum(model, artifacts)
    cpu = ort.InferenceSession(model, providers=["CPUExecutionProvider"]) if tidl else None
    ad = s.get_inputs()[0].name
    pm, pf, pb, sure = [], [], [], []
    for d in dosyalar:
        v = np.load(d); dusuk, yuksek = v["dusuk"], v["yuksek"]          # (360,480,3), (720,960,3) uint8
        x = (dusuk.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        if not sure:
            s.run(None, {ad: x})                                           # isinma
        t = time.perf_counter(); y = s.run(None, {ad: x})[0][0]; sure.append((time.perf_counter() - t) * 1000)
        pm.append(psnr(y.transpose(1, 2, 0) * 255.0, yuksek))
        yf = cpu.run(None, {ad: x})[0][0] if cpu else y                    # float referans (CPU)
        pf.append(psnr(yf.transpose(1, 2, 0) * 255.0, yuksek))
        pb.append(psnr(bicubic_x2(dusuk), yuksek))
    return {
        "sr_ornek_sayisi": len(dosyalar),
        "sr_psnr_model_db": round(float(np.mean(pm)), 3),                  # calisan surum (TIDL varsa INT8, C7x)
        "sr_psnr_model_float_cpu_db": round(float(np.mean(pf)), 3),        # ayni model, float, CPU
        "sr_psnr_bicubic_db": round(float(np.mean(pb)), 3),
        "sr_psnr_kazanc_db": round(float(np.mean(pm) - np.mean(pb)), 3),
        "sr_psnr_kazanc_float_db": round(float(np.mean(pf) - np.mean(pb)), 3),
        "sr_modelin_daha_iyi_oldugu_ornek_orani": round(float(np.mean(np.array(pm) > np.array(pb))), 3),
        "sr_gecikme_ort_ms": round(float(np.mean(sure)), 2),
        "sr_gecikme_p95_ms": round(float(np.percentile(sure, 95)), 2),
        "sr_fps": round(1000.0 / float(np.mean(sure)), 1),
        "sr_hizlandirici_kullanildi": tidl,
    }
