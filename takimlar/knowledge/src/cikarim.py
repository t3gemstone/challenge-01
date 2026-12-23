"""Modeli yükler ve 0,5 s'lik bir pencere için drone olasılığını verir.

Kartta TIDL hızlandırıcısı (C7x/MMA) kullanılır: `model/artifacts/` varsa ve onnxruntime'da
TIDLExecutionProvider bulunuyorsa ağın tamamı hızlandırıcıda çalışır. Yoksa (geliştirme
bilgisayarı ya da --cpu) aynı ONNX modeli CPU'da çalışır. Log-mel her durumda CPU'da hesaplanır.

Yalnızca numpy ve onnxruntime gerekir.
"""
from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np

import ozellik

# Karar kuralı: son ORTALAMA_SN saniyedeki pencere olasılıklarının ortalaması ESIK'i geçerse alarm.
# Kalibrasyon oturumlarıyla seçilir; test setine bakılarak DEĞİŞTİRİLMEZ.
# 19 Ara: v6_mn10 (son ağırlık), O1 TIDL çıktısı, 1.035 kalibrasyon klibi (568 drone, 467 drone yok).
# Ölçüt: ortalama <= 2 s, yanlış alarm toplamda ve kaynak ortalamasında <= %1; bu ayarlar içinde en çok
# drone yakalayan. Seçilen: 2 s / 0,90, 499/568 drone, 4/467 yanlış alarm, görülmemiş Freesound drone 53/73.
# Ön kayıtlı kuraldan sapma ve gerekçesi training/README.md'de (19 Aralık · v6).
ESIK = 0.90
ORTALAMA_SN = 2.0

TAKIM_DIZINI = Path(__file__).resolve().parents[1]
VARSAYILAN_MODEL = TAKIM_DIZINI / "model" / "drone_mn10.onnx"
VARSAYILAN_ARTIFACTS = TAKIM_DIZINI / "model" / "artifacts"


def sinirli_kazanc(x):
    # Tepe -30 dBFS altındaysa en çok +20 dB. Sessizliğe bölme yok.
    tepe = float(np.max(np.abs(x)))
    return x * min(10.0, max(1.0, 10 ** (-30 / 20) / max(tepe, 1e-9)))


class DroneModeli:
    def __init__(self, model_yolu: Path | str = VARSAYILAN_MODEL,
                 artifacts: Path | str | None = VARSAYILAN_ARTIFACTS, cpu: bool = False):
        import onnxruntime as ort

        self.model_yolu = Path(model_yolu)
        mevcut = ort.get_available_providers()
        artifacts = Path(artifacts) if artifacts else None
        tidl_var = "TIDLExecutionProvider" in mevcut
        if not cpu and tidl_var and artifacts and artifacts.is_dir() and any(artifacts.iterdir()):
            self.oturum = ort.InferenceSession(
                str(self.model_yolu),
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": str(artifacts)}, {}])
            if "TIDLExecutionProvider" in self.oturum.get_providers():
                self.arka_uc = "TIDL (C7x/MMA)"
            else:
                self.arka_uc = "CPU"
                print("UYARI: TIDL oturumu açılamadı, CPU kullanılıyor", flush=True)
        else:
            secenek = ort.SessionOptions()
            secenek.intra_op_num_threads = int(os.environ.get("CPU_IS_PARCACIGI", "2"))
            self.oturum = ort.InferenceSession(str(self.model_yolu), secenek,
                                               providers=["CPUExecutionProvider"])
            self.arka_uc = "CPU"
            if not cpu and tidl_var:
                print(f"UYARI: {artifacts} bulunamadı, model CPU'da çalışıyor", flush=True)
        self.giris = self.oturum.get_inputs()[0].name

    def tahmin(self, pencere: np.ndarray) -> tuple[float, np.ndarray]:
        """pencere: (8000,) float, [-1, 1]. Dönüş: (drone olasılığı, log-mel (128, 51)) — arayüz için."""
        mel = ozellik.log_mel(pencere)
        logit = self.oturum.run(None, {self.giris: mel[None, None]})[0][0].astype(np.float64)
        logit -= logit.max()
        e = np.exp(logit)
        return float(e[1] / e.sum()), mel

    def olasilik(self, pencere: np.ndarray) -> float:
        """pencere: (8000,) float, [-1, 1]. Dönüş: drone olasılığı (softmax)."""
        return self.tahmin(pencere)[0]


class KararVerici:
    """Son `ortalama_sn` saniyedeki pencere olasılıklarının ortalaması `esik`'i geçerse alarm.

    Kart uygulaması (dinle.py) ile değerlendirme (degerlendir.py) aynı kuralı kullanır.
    """

    def __init__(self, esik: float = ESIK, ortalama_sn: float = ORTALAMA_SN, adim_sn: float = 0.5):
        self.esik = esik
        self.n = max(1, round(ortalama_sn / adim_sn))
        self.gecmis: list[float] = []

    def ekle(self, p: float) -> tuple[float, bool]:
        self.gecmis.append(p)
        if len(self.gecmis) > self.n:
            self.gecmis.pop(0)
        ort = float(np.mean(self.gecmis))
        # Pencere dolmadan alarm verme (ilk saniyelerde tek bir sivri değer alarm yaptırmasın)
        return ort, len(self.gecmis) == self.n and ort > self.esik


def klip_alarmi(olasiliklar, esik: float = ESIK, ortalama_sn: float = ORTALAMA_SN, adim_sn: float = 0.5):
    """Bir klibin pencere olasılıklarına KararVerici'nin kuralını uygular (toplu hali).

    Dönüş: (alarm verildi mi, ilk alarmın klip başından saniyesi ya da None).
    Canlı uygulamadaki gibi karar penceresi dolmadan alarm verilmez: klip pencereden kısaysa alarm yoktur.
    """
    p = np.asarray(olasiliklar, dtype=np.float64)
    n = max(1, round(ortalama_sn / adim_sn))
    if len(p) < n:
        return False, None
    kayan = np.convolve(p, np.ones(n) / n, mode="valid")  # kayan[i]: pencereler i..i+n-1
    yerler = np.flatnonzero(kayan > esik)
    if len(yerler) == 0:
        return False, None
    return True, float((yerler[0] + n) * adim_sn)


def wav_oku(yol: Path | str) -> np.ndarray:
    """16 bit PCM WAV'ı 16 kHz mono float32'ye çevirir (gerekirse basit yeniden örnekleme)."""
    with wave.open(str(yol), "rb") as w:
        kanal, genislik, hiz, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        ham = w.readframes(n)
    if genislik == 2:
        x = np.frombuffer(ham, dtype="<i2").astype(np.float32) / 32768.0
    elif genislik == 4:
        x = np.frombuffer(ham, dtype="<i4").astype(np.float32) / 2147483648.0
    elif genislik == 1:
        x = (np.frombuffer(ham, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"{yol}: desteklenmeyen örnek genişliği {genislik}")
    if kanal > 1:
        x = x.reshape(-1, kanal).mean(axis=1)
    if hiz != ozellik.ORNEKLEME_HIZI:
        yeni_n = int(round(len(x) * ozellik.ORNEKLEME_HIZI / hiz))
        x = np.interp(np.linspace(0, len(x) - 1, yeni_n), np.arange(len(x)), x).astype(np.float32)
    return x


def pencereler(x: np.ndarray, adim: int = ozellik.PENCERE_ORNEK):
    """Sinyali 0,5 s'lik pencerelere böler; kısa sinyal sıfırla tamamlanır."""
    p = ozellik.PENCERE_ORNEK
    if len(x) < p:
        x = np.pad(x, (0, p - len(x)))
    for bas in range(0, len(x) - p + 1, adim):
        yield x[bas:bas + p]
