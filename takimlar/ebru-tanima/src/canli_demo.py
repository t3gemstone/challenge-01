#!/usr/bin/env python3
"""Ebru turu tanima - canli demo (T3 Gemstone O1).

Kameradan goruntu alir -> modeli kartta calistirir (TIDL hizlandirici ya da CPU)
-> sonucu ekrana (HDMI) ve terminale yazar.

Kullanim (kartta, root olarak):
    sudo su
    source /opt/t3-edgeai-env
    cd /home/gemstone/ebru
    python3 canli_demo.py --tidl artifacts                 # USB kamera (/dev/video0)
    python3 canli_demo.py --tidl artifacts --kamera 2      # baska kamera numarasi
    python3 canli_demo.py --tidl artifacts --klasor test_gorseller   # kamera yokken deneme

Ekran: once pencere (masaustu varsa), olmazsa /dev/fb0 cerceve tamponu (HDMI),
o da olmazsa sadece terminal. Cikmak icin Ctrl+C (pencerede q).
"""
import argparse, os, sys, time
import numpy as np
import cv2
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="ebru_nchw.onnx")
ap.add_argument("--siniflar", default="siniflar.txt")
ap.add_argument("--tidl", default=None, help="TIDL artifacts klasoru (yoksa CPU)")
ap.add_argument("--kamera", default="0", help="kamera numarasi ya da /dev/videoX ya da GStreamer hatti")
ap.add_argument("--klasor", default=None, help="kamera yerine bu klasordeki goruntuleri dongude goster")
ap.add_argument("--ekran", default="oto", choices=["oto", "pencere", "fb", "yok"])
ap.add_argument("--esik", type=float, default=0.55, help="bu guvenin altinda 'emin degilim' yaz")
a = ap.parse_args()

SINIFLAR = [s.strip() for s in open(a.siniflar, encoding="utf-8") if s.strip()]
# Ekranda gosterilecek kisa bilgi kartlari (OpenCV yazisi Turkce harf desteklemedigi icin ASCII)
BILGI = {
    "battal":        ("Battal Ebru",        "En temel ebru: boyalar tekneye serpilir, sekil verilmez."),
    "bulbul_yuvasi": ("Bulbul Yuvasi",      "Tarakli zemin uzerinde ic ice sarmal (helezon) desenler."),
    "cicekli":       ("Cicekli Ebru",       "Lale, karanfil, gul gibi cicekler damlatilarak cizilir."),
    "sal":           ("Sal Ebru",           "Gel-git ustune S kivrimlariyla kasmir sali deseni."),
    "tarak":         ("Tarakli Ebru",       "Gel-git zemin uzerinden sik disli tarak gecirilir."),
}

# ---------- Model ----------
if a.tidl:
    oturum = ort.InferenceSession(a.model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                  provider_options=[{"artifacts_folder": a.tidl, "debug_level": 0}, {}])
else:
    oturum = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
giris = oturum.get_inputs()[0]
NCHW = giris.shape[1] == 3
hizlandirici = "TIDL (C7x NPU)" if a.tidl and "TIDLExecutionProvider" in oturum.get_providers() else "CPU"
print("Calistirma saglayicisi:", oturum.get_providers(), "->", hizlandirici)

def on_isle(bgr):
    """Egitimle ayni: 256x256'ya boyutlandir, ortadan 224x224 kes."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    k = rgb[16:240, 16:240].astype(np.float32)
    if NCHW:
        return (k / 127.5 - 1.0).transpose(2, 0, 1)[None].copy()
    return k[None]

# ---------- Goruntu kaynagi ----------
if a.klasor:
    dosyalar = sorted(os.path.join(a.klasor, f) for f in os.listdir(a.klasor)
                      if f.lower().endswith((".jpg", ".jpeg", ".png")))
    def kare_al(_i=[0]):
        time.sleep(1.5)                      # her goruntu 1,5 sn ekranda kalsin
        f = dosyalar[_i[0] % len(dosyalar)]; _i[0] += 1
        return cv2.imread(f)
else:
    k = a.kamera
    if k.isdigit():
        kap = cv2.VideoCapture(int(k), cv2.CAP_V4L2)
    elif k.startswith("/dev/"):
        kap = cv2.VideoCapture(k, cv2.CAP_V4L2)
    else:                                    # GStreamer hatti (CSI kamera icin)
        kap = cv2.VideoCapture(k, cv2.CAP_GSTREAMER)
    kap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); kap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not kap.isOpened():
        sys.exit(f"Kamera acilamadi: {k}  (ls /dev/video* ile numarayi kontrol et)")
    def kare_al():
        ok, kare = kap.read()
        return kare if ok else None

# ---------- Ekran ----------
class FB:
    """Linux cerceve tamponuna (/dev/fb0) dogrudan yazar: masaustu olmadan HDMI'da goruntu."""
    def __init__(self):
        g, y = open("/sys/class/graphics/fb0/virtual_size").read().strip().split(",")
        self.w, self.h = int(g), int(y)
        self.bpp = int(open("/sys/class/graphics/fb0/bits_per_pixel").read())
        self.stride = int(open("/sys/class/graphics/fb0/stride").read()) if os.path.exists(
            "/sys/class/graphics/fb0/stride") else self.w * self.bpp // 8
        self.f = open("/dev/fb0", "r+b")
    def goster(self, bgr):
        img = cv2.resize(bgr, (self.w, self.h))
        if self.bpp == 32:
            px = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        else:
            px = cv2.cvtColor(img, cv2.COLOR_BGR2BGR565)
        satir = px.reshape(self.h, -1)
        if satir.shape[1] < self.stride:     # satir sonu dolgusu
            satir = np.pad(satir, ((0, 0), (0, self.stride - satir.shape[1])))
        self.f.seek(0); self.f.write(satir.tobytes())

ekran = None
if a.ekran in ("oto", "pencere") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    try:
        cv2.namedWindow("Ebru", cv2.WINDOW_NORMAL); cv2.setWindowProperty("Ebru", cv2.WND_PROP_FULLSCREEN, 1)
        ekran = "pencere"
    except cv2.error:
        ekran = None
if ekran is None and a.ekran in ("oto", "fb") and os.path.exists("/dev/fb0"):
    try:
        fb = FB(); ekran = "fb"; print(f"Ekran: /dev/fb0 {fb.w}x{fb.h} {fb.bpp}bit")
    except Exception as e:
        print("fb0 kullanilamadi:", e)
print("Ekran modu:", ekran or "sadece terminal")

def ciz(kare, sinif, guven, ms, fps):
    h, w = kare.shape[:2]
    tuval = np.zeros((h + 150, w, 3), np.uint8); tuval[:h] = kare
    if guven >= a.esik:
        ad, aciklama = BILGI.get(sinif, (sinif, ""))
        renk = (80, 220, 80)
    else:
        ad, aciklama, renk = "Emin degilim", "Desene daha yakin ve duz tutun.", (0, 200, 255)
    cv2.putText(tuval, f"{ad}  %{guven*100:.0f}", (12, h + 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, renk, 3)
    cv2.putText(tuval, aciklama, (12, h + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
    cv2.putText(tuval, f"{hizlandirici} | cikarim {ms:.1f} ms | {fps:.1f} FPS | T3 Gemstone O1",
                (12, h + 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    return tuval

# ---------- Ana dongu ----------
son = time.time(); fps = 0.0; ort_olas = None
try:
    while True:
        kare = kare_al()
        if kare is None:
            print("Kare alinamadi"); time.sleep(0.2); continue
        x = on_isle(kare)
        t0 = time.perf_counter()
        olas = oturum.run(None, {giris.name: x})[0][0]
        ms = (time.perf_counter() - t0) * 1000
        # Titremeyi azaltmak icin son karelerin olasiliklarini yumusat (ustel ortalama)
        ort_olas = olas if ort_olas is None or a.klasor else 0.7 * ort_olas + 0.3 * olas
        i = int(np.argmax(ort_olas)); g = float(ort_olas[i])
        simdi = time.time(); fps = 0.9 * fps + 0.1 / max(simdi - son, 1e-3); son = simdi
        print(f"\r{SINIFLAR[i]:14s} %{g*100:5.1f}  {ms:6.1f} ms  {fps:5.1f} FPS   ", end="", flush=True)
        if ekran:
            cikti = ciz(kare, SINIFLAR[i], g, ms, fps)
            if ekran == "pencere":
                cv2.imshow("Ebru", cikti)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                fb.goster(cikti)
except KeyboardInterrupt:
    pass
print("\nBitti.")
