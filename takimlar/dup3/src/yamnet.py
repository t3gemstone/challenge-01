"""YAMNet (Apache-2.0, ONNX) -> 1024 boyutlu embedding. Girdi: 16 kHz mono float32 dalga biçimi."""
import numpy as np


class Gomucu:
    MIN_ORNEK = 15600  # 0.975 sn; YAMNet için en az bir pencere

    def __init__(self, onnx_yolu, saglayici="CPUExecutionProvider"):
        import onnxruntime as ort
        self.oturum = ort.InferenceSession(str(onnx_yolu), providers=[saglayici])
        self.giris = self.oturum.get_inputs()[0].name
        self.cikis_idx = None  # ilk çalıştırmada son boyutu 1024 olan çıktı seçilir

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if len(x) < self.MIN_ORNEK:
            x = np.pad(x, (0, self.MIN_ORNEK - len(x)))
        ciktilar = self.oturum.run(None, {self.giris: x})
        if self.cikis_idx is None:
            adaylar = [i for i, c in enumerate(ciktilar) if c.ndim == 2 and c.shape[1] == 1024]
            if not adaylar:
                raise RuntimeError("1024 boyutlu embedding çıktısı bulunamadı: " + str([c.shape for c in ciktilar]))
            self.cikis_idx = adaylar[0]
        return ciktilar[self.cikis_idx]  # (kare, 1024)
