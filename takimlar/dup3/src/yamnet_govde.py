"""YAMNet'i iki parçaya böler: (1) log-mel (numpy, CPU) ve (2) sabit şekilli [1,1,96,64] CNN gövdesi (yalnızca Conv/Relu/
GlobalAveragePool; TIDL/C7x'e derlenmeye uygun). Çıktı, tam YAMNet ONNX'iyle aynı 1024 boyutlu embedding'dir.
Gövde modelini TIDL ile derlenmiş artifact'larla değiştirmek için `oturum` yerine TIDL çalıştırıcısı verilebilir."""
import numpy as np

SR, WIN, HOP, NFFT, NMEL = 16000, 400, 160, 512, 64
PATCH, PATCH_HOP = 96, 48     # 0.96 sn'lik yama, 0.48 sn adım
MIN_ORNEK = 15600


def _mel_matrisi(fmin=125.0, fmax=7500.0):
    hz2mel = lambda f: 1127.0 * np.log(1 + f / 700.0)  # noqa: E731
    sp = hz2mel(np.linspace(0, SR / 2, NFFT // 2 + 1))
    k = np.linspace(hz2mel(fmin), hz2mel(fmax), NMEL + 2)
    w = np.zeros((NFFT // 2 + 1, NMEL))
    for i in range(NMEL):
        lo, c, hi = k[i:i + 3]
        w[:, i] = np.maximum(0, np.minimum((sp - lo) / (c - lo), (hi - sp) / (hi - c)))
    w[0, :] = 0
    return w.astype(np.float32)


_MEL = _mel_matrisi()
_PENCERE = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)).astype(np.float32)


def log_mel(x):
    from numpy.lib.stride_tricks import sliding_window_view
    fr = sliding_window_view(np.asarray(x, np.float32), WIN)[::HOP] * _PENCERE
    return np.log(np.abs(np.fft.rfft(fr, NFFT, axis=1)).astype(np.float32) @ _MEL + 0.001).astype(np.float32)


class GovdeGomucu:
    def __init__(self, govde_onnx, saglayici="CPUExecutionProvider", tidl_artifacts=None):
        """tidl_artifacts verilirse gövde C7x (TIDL) üzerinde koşar (kart: root + `source /opt/t3-edgeai-env` +
        PYTHONNOUSERSITE=1 gerekir); oturum açılamazsa CPU'ya düşer."""
        import onnxruntime as ort
        self.tidl = False
        if tidl_artifacts:
            try:
                self.oturum = ort.InferenceSession(
                    str(govde_onnx), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                    provider_options=[{"tidl_tools_path": "/usr/lib", "artifacts_folder": str(tidl_artifacts),
                                       "debug_level": 0}, {}])
                self.tidl = "TIDLExecutionProvider" in self.oturum.get_providers()
            except Exception as e:  # noqa: BLE001
                print("[uyarı] TIDL açılamadı, CPU'ya düşülüyor:", str(e).splitlines()[0][:120])
                self.oturum = None
        else:
            self.oturum = None
        if self.oturum is None:
            self.oturum = ort.InferenceSession(str(govde_onnx), providers=[saglayici])
        self.giris = self.oturum.get_inputs()[0].name

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if len(x) < MIN_ORNEK:
            x = np.pad(x, (0, MIN_ORNEK - len(x)))
        m = log_mel(x)
        n = (len(m) - PATCH) // PATCH_HOP + 1
        out = [self.oturum.run(None, {self.giris: m[i * PATCH_HOP:i * PATCH_HOP + PATCH][None, None]})[0][0]
               for i in range(n)]
        return np.stack(out)
