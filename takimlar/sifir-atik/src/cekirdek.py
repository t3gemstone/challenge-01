"""Sifir Atik Asistani - ortak cekirdek modul.

Iki asamali cikarim:
  1) Omurga (RegNetX-200MF / MobileNetV2, TI Model Zoo, SDK 11.0 icin derlenmis TIDL artefaktlari)
     C7x/MMA hizlandiricisinda (TIDLExecutionProvider) calisir ve 1000 boyutlu bir ozellik vektoru uretir.
  2) Bu ozelliklerin uzerine kendi verimizle egittigimiz softmax (lojistik) regresyon siniflandiricisi
     CPU'da calisir (numpy, ~0.05 ms).

Bu dosya yalnizca numpy, onnxruntime (referans ortamda hazir) ve Pillow kullanir.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.exit("Pillow bulunamadi. Kurmak icin: pip3 install Pillow==10.4.0")

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
VARSAYILAN_OMURGA = TAKIM_DIZINI / "model" / "omurga"
VARSAYILAN_SINIFLANDIRICI = TAKIM_DIZINI / "model" / "siniflandirici.npz"

# ImageNet ortalama/olcek degerleri (TI Model Zoo torchvision modelleriyle ayni)
IMAGENET_ORTALAMA = [123.675, 116.28, 103.53]
IMAGENET_OLCEK = [0.017125, 0.017507, 0.017429]


def log(*mesaj):
    print("[cekirdek]", *mesaj, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- param.yaml


def _yaml_oku(yol: Path) -> dict:
    """param.yaml'i okur. PyYAML yoksa bos sozluk dondurur (varsayilanlar kullanilir)."""
    if not yol.is_file():
        return {}
    try:
        import yaml  # type: ignore

        with open(yol, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as hata:  # PyYAML yok ya da dosya okunamadi
        log(f"param.yaml okunamadi ({hata}); varsayilan on isleme kullanilacak")
        return {}


class OmurgaAyarlari:
    """Model klasorunden (TI Model Zoo yapisi) onnx yolu, artefakt klasoru ve on isleme ayarlari."""

    def __init__(self, model_dizini: Path):
        self.dizin = Path(model_dizini).resolve()
        if not self.dizin.is_dir():
            raise FileNotFoundError(
                f"Model klasoru yok: {self.dizin}\n"
                "Once kartta 'sudo bash model/hazirla.sh' calistirin (bkz. YARIN_ADIM_ADIM.md)."
            )
        param = _yaml_oku(self.dizin / "param.yaml")
        on = param.get("preprocess", {}) or {}
        oturum = param.get("session", {}) or {}

        # onnx dosyasi
        model_yolu = oturum.get("model_path")
        if isinstance(model_yolu, list):
            model_yolu = model_yolu[0] if model_yolu else None
        aday = None
        if model_yolu:
            aday = (self.dizin / model_yolu) if not os.path.isabs(model_yolu) else Path(model_yolu)
            if not aday.is_file():
                aday = self.dizin / "model" / Path(model_yolu).name
        if not aday or not aday.is_file():
            bulunan = sorted(glob.glob(str(self.dizin / "**" / "*.onnx"), recursive=True))
            if not bulunan:
                raise FileNotFoundError(f"{self.dizin} altinda .onnx dosyasi bulunamadi")
            aday = Path(bulunan[0])
        self.onnx = aday.resolve()

        # artefakt klasoru
        artefakt = oturum.get("artifacts_folder", "artifacts")
        artefakt = Path(artefakt) if os.path.isabs(str(artefakt)) else self.dizin / str(artefakt)
        if not artefakt.is_dir():
            artefakt = self.dizin / "artifacts"
        self.artefakt = artefakt.resolve()

        # on isleme
        def sayi(deger, varsayilan):
            if isinstance(deger, (list, tuple)):
                deger = deger[0] if deger else varsayilan
            try:
                return int(deger)
            except (TypeError, ValueError):
                return varsayilan

        self.yeniden_boyut = sayi(on.get("resize"), 256)
        self.kirp = sayi(on.get("crop"), 224)
        self.ortalama = list(on.get("mean") or IMAGENET_ORTALAMA)
        self.olcek = list(on.get("scale") or IMAGENET_OLCEK)
        self.kanal_ters = bool(on.get("reverse_channels", False))
        self.yerlesim = str(on.get("data_layout") or oturum.get("input_data_layout") or "NCHW").upper()
        self.girdi_optimizasyonu = bool(oturum.get("input_optimization", False))

    def ozet(self) -> dict:
        return {
            "onnx": str(self.onnx),
            "artefakt": str(self.artefakt),
            "yeniden_boyut": self.yeniden_boyut,
            "kirp": self.kirp,
            "yerlesim": self.yerlesim,
            "girdi_optimizasyonu": self.girdi_optimizasyonu,
        }


# --------------------------------------------------------------------------- on isleme


def goruntu_ac(yol) -> Image.Image:
    """Dosyadan RGB goruntu acar."""
    with Image.open(yol) as g:
        return g.convert("RGB")


def kirpilmis(goruntu: Image.Image, yeniden_boyut: int, kirp: int) -> Image.Image:
    """Kisa kenari `yeniden_boyut` olacak sekilde olcekler, ortadan `kirp`x`kirp` keser."""
    g, y = goruntu.size
    oran = yeniden_boyut / min(g, y)
    yeni = (max(kirp, round(g * oran)), max(kirp, round(y * oran)))
    goruntu = goruntu.resize(yeni, Image.BILINEAR)
    g, y = goruntu.size
    sol, ust = (g - kirp) // 2, (y - kirp) // 2
    return goruntu.crop((sol, ust, sol + kirp, ust + kirp))


def kirpma_kutusu(genislik: int, yukseklik: int, yeniden_boyut: int = 256, kirp: int = 224):
    """Orijinal goruntude modele giden bolgenin kutusu (onizlemede cizmek icin)."""
    oran = yeniden_boyut / min(genislik, yukseklik)
    kenar = kirp / oran
    sol = (genislik - kenar) / 2
    ust = (yukseklik - kenar) / 2
    return int(sol), int(ust), int(sol + kenar), int(ust + kenar)


# --------------------------------------------------------------------------- omurga (hizlandirici)


class Omurga:
    """ONNX Runtime oturumu. Varsayilan: TIDLExecutionProvider (hizlandirici), yoksa CPU."""

    def __init__(self, model_dizini=VARSAYILAN_OMURGA, saglayici: str = "tidl", on_isleme: str = "auto"):
        import onnxruntime as ort  # referans ortamda TI'nin derledigi surum

        self.ort = ort
        self.ayar = OmurgaAyarlari(Path(model_dizini))
        self.tidl_aktif = False
        self.oturum = self._oturum_ac(saglayici)
        girdi = self.oturum.get_inputs()[0]
        self.girdi_adi = girdi.name
        self.girdi_tipi = girdi.type  # 'tensor(uint8)' ya da 'tensor(float)'
        self.girdi_sekli = girdi.shape
        self.on_isleme = self._on_isleme_sec(on_isleme)

    # -- oturum
    def _oturum_ac(self, saglayici: str):
        ort = self.ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        mevcut = ort.get_available_providers()
        if saglayici == "tidl":
            if "TIDLExecutionProvider" not in mevcut:
                log("UYARI: TIDLExecutionProvider yok -> CPU ile devam ediliyor. "
                    "Root musunuz ve 'source /opt/t3-edgeai-env' yaptiniz mi?")
            elif not self.ayar.artefakt.is_dir():
                log(f"UYARI: artefakt klasoru yok ({self.ayar.artefakt}) -> CPU ile devam ediliyor")
            else:
                denemeler = [
                    {"artifacts_folder": str(self.ayar.artefakt)},
                    {"artifacts_folder": str(self.ayar.artefakt), "platform": "J7", "version": "8.2"},
                ]
                for secenek in denemeler:
                    try:
                        oturum = ort.InferenceSession(
                            str(self.ayar.onnx), sess_options=so,
                            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                            provider_options=[secenek, {}],
                        )
                        if "TIDLExecutionProvider" in oturum.get_providers():
                            self.tidl_aktif = True
                            log("Omurga TIDL hizlandiricisinda calisiyor (C7x/MMA).")
                            return oturum
                    except Exception as hata:
                        log(f"TIDL oturumu acilamadi ({secenek.keys()}): {hata}")
                log("UYARI: TIDL acilamadi -> CPU ile devam ediliyor")
        oturum = ort.InferenceSession(str(self.ayar.onnx), sess_options=so, providers=["CPUExecutionProvider"])
        log("Omurga CPU'da calisiyor.")
        return oturum

    # -- on isleme
    def _on_isleme_sec(self, istenen: str) -> str:
        if "uint8" in self.girdi_tipi:
            return "ham"  # model 0-255 uint8 bekliyor; normalizasyon modelin icinde
        if istenen in ("ham", "normalize"):
            return istenen
        # auto: float girdi. TI'nin 'input_optimization' ayari acikse normalizasyon modele gomulmustur.
        return "ham" if self.ayar.girdi_optimizasyonu else "normalize"

    def tensore_cevir(self, goruntu: Image.Image, on_isleme: str | None = None) -> np.ndarray:
        mod = on_isleme or self.on_isleme
        k = kirpilmis(goruntu, self.ayar.yeniden_boyut, self.ayar.kirp)
        dizi = np.asarray(k, dtype=np.uint8)  # HWC, RGB
        if self.ayar.kanal_ters:
            dizi = dizi[:, :, ::-1]
        if "uint8" in self.girdi_tipi:
            tensor = dizi
        elif mod == "ham":
            tensor = dizi.astype(np.float32)
        else:
            tensor = (dizi.astype(np.float32) - np.array(self.ayar.ortalama, np.float32)) * np.array(
                self.ayar.olcek, np.float32)
        if self.ayar.yerlesim == "NCHW":
            tensor = np.transpose(tensor, (2, 0, 1))
        return np.ascontiguousarray(tensor[None, ...])

    # -- cikarim
    def ham_cikti(self, tensor: np.ndarray) -> np.ndarray:
        cikti = self.oturum.run(None, {self.girdi_adi: tensor})[0]
        return np.asarray(cikti, dtype=np.float32).reshape(-1)

    def ozellik(self, goruntu: Image.Image, on_isleme: str | None = None) -> np.ndarray:
        return ozellik_donustur(self.ham_cikti(self.tensore_cevir(goruntu, on_isleme)))


def ozellik_donustur(cikti: np.ndarray) -> np.ndarray:
    """Model olasilik (softmax) veriyorsa logaritmasini alir; logit veriyorsa aynen birakir."""
    cikti = cikti.astype(np.float32)
    if cikti.min() >= 0.0 and cikti.max() <= 1.0 and abs(float(cikti.sum()) - 1.0) < 1e-2:
        return np.log(cikti + 1e-6)
    return cikti


def entropi(cikti: np.ndarray) -> float:
    """Ham cikti uzerinden ImageNet tahmininin entropisi (dusukse on isleme dogrudur)."""
    x = ozellik_donustur(cikti).astype(np.float64)
    x = x - x.max()
    p = np.exp(x) / np.exp(x).sum()
    return float(-(p * np.log(p + 1e-12)).sum())


# --------------------------------------------------------------------------- siniflandirici (CPU)


class Siniflandirici:
    """Standardizasyon + softmax regresyonu. Agirliklar training/egit.py ile uretilir."""

    def __init__(self, yol=VARSAYILAN_SINIFLANDIRICI):
        yol = Path(yol)
        if not yol.is_file():
            raise FileNotFoundError(f"Siniflandirici yok: {yol} (once training/egit.py calistirin)")
        veri = np.load(yol, allow_pickle=False)
        self.W = veri["W"].astype(np.float32)
        self.b = veri["b"].astype(np.float32)
        self.mu = veri["mu"].astype(np.float32)
        self.sd = veri["sd"].astype(np.float32)
        self.siniflar = [str(s) for s in veri["siniflar"]]
        self.on_isleme = str(veri["on_isleme"]) if "on_isleme" in veri.files else "auto"
        self.omurga_adi = str(veri["omurga_adi"]) if "omurga_adi" in veri.files else "?"

    def olasiliklar(self, ozellik: np.ndarray) -> np.ndarray:
        z = ((ozellik - self.mu) / self.sd) @ self.W + self.b
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def tahmin(self, ozellik: np.ndarray):
        p = self.olasiliklar(ozellik)
        i = int(np.argmax(p))
        return self.siniflar[i], float(p[i]), p


# --------------------------------------------------------------------------- yardimcilar


GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png")


def sinif_klasorlerini_tara(kok: Path, siniflar=None):
    """kok/<sinif>/*.jpg yapisindan (yol, sinif) listesi."""
    kok = Path(kok)
    if siniflar is None:
        siniflar = sorted(p.name for p in kok.iterdir() if p.is_dir())
    ornekler = []
    for sinif in siniflar:
        klasor = kok / sinif
        if not klasor.is_dir():
            continue
        for yol in sorted(klasor.iterdir()):
            if yol.suffix.lower() in GORUNTU_UZANTILARI:
                ornekler.append((yol, sinif))
    return siniflar, ornekler


def siniflari_oku(yol: Path):
    return [s.strip() for s in Path(yol).read_text(encoding="utf-8").splitlines()
            if s.strip() and not s.strip().startswith("#")]


class Zamanlayici:
    def __init__(self):
        self.t0 = time.perf_counter()

    def ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0


def json_yaz(yol: Path, veri: dict):
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    Path(yol).write_text(json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
