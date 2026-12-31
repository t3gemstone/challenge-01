"""Embedding tabanlı anomali skoru: kNN (kosinüs) ya da Mahalanobis. Eğitim = sağlam kayıtların embedding'leri."""
import json
from pathlib import Path

import numpy as np


def _l2(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


class EmbSkor:
    def __init__(self, gomucu, yontem="knn", k=5):
        self.gomucu, self.yontem, self.k = gomucu, yontem, k
        self.banka = None
        self.mu = self.icov = None
        self.esik = None

    # --- eğitim ---
    def egit(self, embler, max_banka=5000, seed=0):
        e = np.concatenate(embler).astype(np.float32)
        if self.yontem == "knn":
            e = _l2(e)
            if len(e) > max_banka:
                e = e[np.random.default_rng(seed).choice(len(e), max_banka, replace=False)]
            self.banka = e
        else:
            self.mu = e.mean(0)
            c = np.cov(e - self.mu, rowvar=False)
            a = 0.1  # büzülme: az örnekte kovaryans tersinin kararlı olması için
            c = (1 - a) * c + a * np.trace(c) / len(c) * np.eye(len(c))
            self.icov = np.linalg.inv(c).astype(np.float32)

    # --- skor ---
    def kare_skorlari(self, emb):
        if self.yontem == "knn":
            q = _l2(emb.astype(np.float32))
            d = np.maximum(2.0 - 2.0 * q @ self.banka.T, 0.0)
            k = min(self.k, d.shape[1])
            return np.sort(np.partition(d, k - 1, axis=1)[:, :k], axis=1).mean(1)
        z = emb - self.mu
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", z, self.icov, z), 0.0))

    def skor(self, x):
        return float(self.kare_skorlari(self.gomucu(x)).mean())

    # --- kaydet / yükle ---
    def kaydet(self, klasor):
        klasor = Path(klasor); klasor.mkdir(parents=True, exist_ok=True)
        veri = {"banka": self.banka} if self.yontem == "knn" else {"mu": self.mu, "icov": self.icov}
        np.savez(klasor / "emb.npz", **veri)
        cfg = {"yontem": self.yontem, "k": self.k, "esik": self.esik}
        if getattr(self, "govde", None):
            cfg["govde"] = self.govde   # banka hangi yöntemle çıkarıldı: "tidl" ya da "cpu"
        (klasor / "emb.json").write_text(json.dumps(cfg))

    @classmethod
    def yukle(cls, klasor, gomucu=None, saglayici="CPUExecutionProvider"):
        klasor = Path(klasor)
        cfg = json.loads((klasor / "emb.json").read_text())
        if gomucu is None:
            import os
            tidl = klasor / "tidl"   # klasörde tidl/{yamnet_govde_si.onnx,artifacts} ve TIDL sağlayıcısı varsa C7x otomatik kullanılır
            try:                     # SES_TIDL=0 ile kapatılır; TIDL yoksa/açılamazsa sessizce CPU'ya düşer
                import onnxruntime as _ort
                tidl_var = "TIDLExecutionProvider" in _ort.get_available_providers()
            except Exception:  # noqa: BLE001
                tidl_var = False
            if (os.environ.get("SES_TIDL", "auto") != "0" and tidl_var and (tidl / "artifacts").is_dir()
                    and cfg.get("govde") != "cpu"):   # banka CPU ile çıkarıldıysa canlıda da CPU (tutarlılık)
                from yamnet_govde import GovdeGomucu
                gomucu = GovdeGomucu(tidl / "yamnet_govde_si.onnx", saglayici, tidl / "artifacts")
            else:
                from yamnet import Gomucu
                gomucu = Gomucu(klasor / "yamnet.onnx", saglayici)
        s = cls(gomucu, cfg["yontem"], cfg["k"])
        z = np.load(klasor / "emb.npz")
        if s.yontem == "knn":
            s.banka = z["banka"]
        else:
            s.mu, s.icov = z["mu"], z["icov"]
        s.esik = cfg["esik"]
        return s
