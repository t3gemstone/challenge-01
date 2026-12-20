"""
Kamera ile canlı ebru türü tanıma uygulaması. Tüm çıkarım O1 kartında yapılır, internet gerekmez.

Akış:  kamera (IMX219 CSI ya da USB)  ->  ön işleme  ->  model (TIDL / CPU)  ->  ekran + bilgi kartı

Kullanım (kartta, root olarak, `source /opt/t3-edgeai-env` sonrası):
    python3 src/uygulama.py --kamera imx219 --ekran hdmi
    python3 src/uygulama.py --kamera usb --ekran yok          # yalnızca terminale yazar
    python3 src/uygulama.py --kamera imx219 --ekran spi       # 1,14" SPI ekran (ST7789)
    python3 src/uygulama.py --resim ornek.jpg                 # kamera olmadan tek görselle dene
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebru_model as em

ap = argparse.ArgumentParser()
ap.add_argument("--kamera", choices=["imx219", "usb"], default="imx219")
ap.add_argument("--aygit", default="/dev/video-imx219-cam0",
                help="gem-camera-setup çıktısındaki aygıt (USB için ör. /dev/video0)")
ap.add_argument("--genislik", type=int, default=640)
ap.add_argument("--yukseklik", type=int, default=480)
ap.add_argument("--ekran", choices=["hdmi", "spi", "yok"], default="hdmi",
                help="hdmi: masaüstü varsa pencere, yoksa (Minimal imaj) /dev/fb0 çerçeve tamponu")
ap.add_argument("--esik", type=float, default=0.55, help="bu güvenin altında 'emin değilim' der")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--resim", help="kamera yerine tek bir görsel dosyası")
a = ap.parse_args()

siniflar = em.siniflari_oku()
with open(os.path.join(em.KLASOR, "bilgi_kartlari.json"), encoding="utf-8") as f:
    kartlar = json.load(f)
oturum, saglayici = em.oturum_ac(zorla_cpu=a.cpu)
print("Model hazır, sağlayıcı:", saglayici)


# ---------- Kamera ----------
class GstKamera:
    """GStreamer ile kare okur. IMX219 ham Bayer verir; bayer2rgb ile RGB'ye çevrilir.
    Önce OpenCV'nin GStreamer desteğini dener, yoksa gst-launch çıktısını borudan (pipe) okur."""
    def __init__(self, tur, aygit, g, y):
        self.g, self.y = g, y
        if tur == "imx219":
            # Kartta denenmiş hat: donanım ISP'si (tiovxisp) Bayer'i işler, tiovxmultiscaler küçültür.
            # Önce kamerayı hazırlayın: /opt/edgeai-gst-apps/scripts/setup_cameras.sh
            kaynak = (f"v4l2src device={aygit} io-mode=2 ! queue leaky=2 ! "
                      "video/x-bayer,width=1920,height=1080,format=rggb ! "
                      "tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI "
                      "dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss.bin format-msb=7 "
                      "sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a.bin "
                      "sink_0::device=/dev/v4l-imx219-subdev0 ! video/x-raw,format=NV12 ! "
                      f"tiovxmultiscaler ! video/x-raw,width={g},height={y} ! videoconvert")
        else:
            kaynak = f"v4l2src device={aygit} ! videoconvert ! videoscale"
        self.cap = None
        try:
            import cv2
            hat = kaynak + f" ! video/x-raw,format=BGR,width={g},height={y} ! appsink drop=true max-buffers=2"
            cap = cv2.VideoCapture(hat, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                self.cap = cap
        except ImportError:
            pass
        if self.cap is None:
            komut = ["gst-launch-1.0", "-q"] + kaynak.split() + [
                "!", f"video/x-raw,format=RGB,width={g},height={y}", "!", "fdsink", "fd=1"]
            self.surec = subprocess.Popen(komut, stdout=subprocess.PIPE, bufsize=g * y * 3)

    def oku(self):
        """RGB uint8 kare döndürür."""
        if self.cap is not None:
            ok, bgr = self.cap.read()
            return bgr[:, :, ::-1].copy() if ok else None
        veri = self.surec.stdout.read(self.g * self.y * 3)
        if len(veri) < self.g * self.y * 3:
            return None
        return np.frombuffer(veri, np.uint8).reshape(self.y, self.g, 3)


# ---------- Ekran ----------
def ust_yazi(rgb, satirlar):
    import cv2
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 30 + 26 * len(satirlar)), (0, 0, 0), -1)
    for i, s in enumerate(satirlar):
        # OpenCV'nin yazı tipi Türkçe karakterleri çizemez; sadeleştiriyoruz.
        s = s.translate(str.maketrans("çğıöşüÇĞİÖŞÜâ", "cgiosuCGIOSUa"))
        cv2.putText(bgr, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return bgr

class FB:
    """Linux çerçeve tamponuna (framebuffer, /dev/fb0) doğrudan yazar: masaüstü olmadan HDMI'da görüntü."""
    def __init__(self):
        g, y = open("/sys/class/graphics/fb0/virtual_size").read().strip().split(",")
        self.w, self.h = int(g), int(y)
        self.bpp = int(open("/sys/class/graphics/fb0/bits_per_pixel").read())
        st = "/sys/class/graphics/fb0/stride"
        self.stride = int(open(st).read()) if os.path.exists(st) else self.w * self.bpp // 8
        self.f = open("/dev/fb0", "r+b")

    def goster(self, bgr):
        import cv2
        img = cv2.resize(bgr, (self.w, self.h))
        px = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA if self.bpp == 32 else cv2.COLOR_BGR2BGR565)
        satir = px.reshape(self.h, -1)
        if satir.shape[1] < self.stride:
            satir = np.pad(satir, ((0, 0), (0, self.stride - satir.shape[1])))
        self.f.seek(0); self.f.write(satir.tobytes())

fb = None
if not a.resim and a.ekran == "hdmi" and os.path.exists("/dev/fb0") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    fb = FB()
    print(f"Ekran: /dev/fb0 {fb.w}x{fb.h}")

spi = None
if a.ekran == "spi":
    from ekran_spi import ST7789
    spi = ST7789()


def goster(rgb, sinif, guven, fps):
    kart = kartlar.get(sinif, {})
    baslik = f"{kart.get('ad', sinif)}  %{guven * 100:.0f}" if guven >= a.esik else "Emin degilim..."
    if a.ekran == "yok":
        print(f"\r{baslik:30s} | {fps:5.1f} FPS", end="", flush=True)
        return True
    if a.ekran == "spi":
        spi.kart_goster(rgb, baslik, kart.get("kisa", "") if guven >= a.esik else "")
        return True
    import cv2
    satirlar = [baslik, f"{fps:.1f} FPS  ({saglayici.replace('ExecutionProvider', '')})"]
    if guven >= a.esik:
        satirlar.append(kart.get("kisa", "")[:70])
    if fb is not None:
        fb.goster(ust_yazi(rgb, satirlar))
        return True
    cv2.imshow("Ebru tanima", ust_yazi(rgb, satirlar))
    return cv2.waitKey(1) & 0xFF != ord("q")


# ---------- Ana döngü ----------
if a.resim:
    x = em.dosyadan_hazirla(a.resim)
    p = em.tahmin_et(oturum, x)
    for i in np.argsort(p)[::-1]:
        print(f"{siniflar[i]:15s} %{p[i] * 100:.1f}")
    en = siniflar[int(np.argmax(p))]
    print("\n" + json.dumps(kartlar.get(en, {}), ensure_ascii=False, indent=2))
    sys.exit(0)

kamera = GstKamera(a.kamera, a.aygit, a.genislik, a.yukseklik)
ortalama = None   # son tahminleri yumuşatmak için (titremeyi azaltır)
t_once = time.perf_counter()
fps = 0.0
while True:
    kare = kamera.oku()
    if kare is None:
        print("Kameradan kare okunamadı."); break
    p = em.tahmin_et(oturum, em.hazirla(kare))
    ortalama = p if ortalama is None else 0.7 * ortalama + 0.3 * p   # üstel ortalama (EMA)
    i = int(np.argmax(ortalama))
    simdi = time.perf_counter(); fps = 0.9 * fps + 0.1 / max(simdi - t_once, 1e-6); t_once = simdi
    if not goster(kare, siniflar[i], float(ortalama[i]), fps):
        break
