"""
Ebru modeli için ortak kod: modeli yükleme, görüntüyü hazırlama (ön işleme / preprocessing)
ve tahmin. Hem değerlendirme betiği (degerlendir.py) hem de kamera uygulaması (uygulama.py)
bu dosyayı kullanır; böylece ikisi de görüntüyü eğitimdeki gibi hazırlar.

Çalıştırma sağlayıcısı (execution provider):
  - TIDLExecutionProvider: modeli O1'deki C7x/MMA yapay zekâ hızlandırıcısında çalıştırır.
    Bunun için modelin önceden TIDL için derlenmiş olması (model/tidl/ klasörü) gerekir.
  - CPUExecutionProvider: derlenmiş dosyalar yoksa ya da TIDL açılamazsa yedek (fallback)
    olarak modeli ARM işlemcide çalıştırır.
"""
import os
import numpy as np

KLASOR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIZINI = os.path.join(KLASOR, "..", "model")
ONNX_YOLU = os.path.join(MODEL_DIZINI, "ebru_nchw.onnx")
TIDL_DIZINI = os.path.join(MODEL_DIZINI, "tidl")      # derlenmiş TIDL dosyaları (artifacts), 16 bit
SINIF_YOLU = os.path.join(MODEL_DIZINI, "siniflar.txt")

YUKLEME = 256   # eğitimde görüntüler önce 256x256'ya getirildi
BOYUT = 224     # sonra ortadan 224x224 kesildi (center crop)


def siniflari_oku(yol=SINIF_YOLU):
    with open(yol, encoding="utf-8") as f:
        return [s.strip() for s in f if s.strip()]


def hazirla(rgb):
    """RGB uint8 görüntü (Y, G, 3) -> modelin girişi (1, 3, 224, 224) float32, -1..1.
    Eğitimdeki gibi: 256x256'ya yeniden boyutlandır, ortadan 224x224 kes.
    Kart modeli (ebru_nchw.onnx) kanal-önce (NCHW) girdi bekler ve ölçekleme (normalization)
    modelin dışında, burada yapılır; böylece modelin her katmanı TIDL hızlandırıcısına gider."""
    from PIL import Image
    im = Image.fromarray(rgb).resize((YUKLEME, YUKLEME), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32)
    k = (YUKLEME - BOYUT) // 2
    a = a[k:k + BOYUT, k:k + BOYUT]
    return (a / 127.5 - 1.0).transpose(2, 0, 1)[None].copy()


def dosyadan_hazirla(yol):
    from PIL import Image
    return hazirla(np.asarray(Image.open(yol).convert("RGB")))


def _tidl_calisiyor_mu(zaman_asimi=120):
    """TIDL'i ayrı bir süreçte (subprocess) bir kez dener. Derlenmiş dosyalar kartın
    yazılımıyla uyumsuzsa TIDL çökebilir; ana program çökmesin diye deneme ayrı süreçte yapılır."""
    import subprocess, sys
    kod = ("import sys; sys.path.insert(0, %r); import numpy as np, ebru_model as em; "
           "o, s = em._tidl_oturumu(); "
           "o.run(None, {o.get_inputs()[0].name: np.zeros((1, 3, em.BOYUT, em.BOYUT), np.float32)}); "
           "print('TIDL_TAMAM' if o.get_providers()[0] == 'TIDLExecutionProvider' else 'YOK')") % KLASOR
    try:
        r = subprocess.run([sys.executable, "-c", kod], capture_output=True, text=True, timeout=zaman_asimi)
        return "TIDL_TAMAM" in r.stdout
    except subprocess.TimeoutExpired:
        return False


def _tidl_oturumu():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    oturum = ort.InferenceSession(
        ONNX_YOLU, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{"artifacts_folder": TIDL_DIZINI, "debug_level": 0}, {}], sess_options=so)
    return oturum, "TIDLExecutionProvider"


def oturum_ac(zorla_cpu=False):
    """ONNX Runtime oturumu (session) açar. Önce TIDL'i dener, olmazsa CPU.
    Dönüş: (oturum, kullanılan_sağlayıcı_adı)."""
    import onnxruntime as ort
    mevcut = ort.get_available_providers()
    if (not zorla_cpu and "TIDLExecutionProvider" in mevcut
            and os.path.isdir(TIDL_DIZINI) and os.listdir(TIDL_DIZINI)):
        if _tidl_calisiyor_mu():
            return _tidl_oturumu()
        print("[uyarı] TIDL denemesi başarısız oldu, model CPU'da çalışacak.")
    oturum = ort.InferenceSession(ONNX_YOLU, providers=["CPUExecutionProvider"])
    return oturum, "CPUExecutionProvider"


def tahmin_et(oturum, giris):
    """giris: (1,224,224,3) float32 -> olasılık vektörü (sınıf sayısı,)"""
    ad = oturum.get_inputs()[0].name
    return oturum.run(None, {ad: giris})[0][0]
