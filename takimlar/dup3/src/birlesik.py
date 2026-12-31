"""Birleşik skor: kendi autoencoder'ımız + YAMNet-kNN. Her skor kendi eşiğine bölünür; birleşik skor
max (biri bile aşıyorsa alarm) ya da ortalama alınır. Birleşik eşik = 1.0."""
import json
from pathlib import Path

import numpy as np


class Birlesik:
    """Kademeli karar: önce hafif otoenkoder bakar. Oranı alt sınırın altındaysa (net normal) ya da üst sınırın
    üstündeyse (net arıza) YAMNet hiç çalıştırılmaz; arada kalanlarda ikisinin max'ı alınır. SES_KADEME=0 ile kapatılır."""

    def __init__(self, ae_skor, emb_skor, kural="max", kademe_alt=None, kademe_ust=None, ariza=None):
        import os
        self.ae, self.emb, self.kural = ae_skor, emb_skor, kural
        self.ariza = ariza   # isteğe bağlı: arızalı+normal örnekle eğitilmiş gözetimli başlık (ArizaBaslik)
        self.esik = 1.0
        kapali = os.environ.get("SES_KADEME", "1") == "0"
        self.alt = None if kapali else kademe_alt
        self.ust = None if kapali else kademe_ust
        self.yamnet_cagri = 0
        self.toplam = 0

    def oranlar(self, x):
        return self.ae.skor(x) / self.ae.esik, self.emb.skor(x) / self.emb.esik

    def karar_gerekli_mi(self, a):
        """AE oranı a'ya göre YAMNet'e başvurmak gerekir mi?"""
        if self.alt is not None and a < self.alt:
            return False
        if self.ust is not None and a > self.ust:
            return False
        return True

    def skor(self, x):
        self.toplam += 1
        a = self.ae.skor(x) / self.ae.esik
        if not self.karar_gerekli_mi(a):
            return float(a)
        self.yamnet_cagri += 1
        if self.ariza is not None:               # embedding bir kez çıkarılır; kNN ve arıza başlığı aynı embedding'i kullanır
            e = self.emb.gomucu(x)
            b = float(self.emb.kare_skorlari(e).mean()) / self.emb.esik
            return float(max(a, b, self.ariza.oran(e)))
        b = self.emb.skor(x) / self.emb.esik
        return float(max(a, b) if self.kural == "max" else (a + b) / 2)

    @classmethod
    def yukle(cls, klasor, saglayici="CPUExecutionProvider"):
        from emb_skor import EmbSkor
        from skorlayici import AESkor
        k = Path(klasor)
        cfg = json.loads((k / "birlesik.json").read_text())
        import os
        ariza = None
        if (k / "ariza" / "ariza.npz").exists() and os.environ.get("SES_ARIZA", "1") != "0":   # SES_ARIZA=0: sadece normalle eğitilmiş bileşenler
            from ariza_baslik import ArizaBaslik
            ariza = ArizaBaslik.yukle(k / "ariza")
        return cls(AESkor(k / "ae", saglayici), EmbSkor.yukle(k / "emb", saglayici=saglayici), cfg["kural"],
                   cfg.get("kademe_alt"), cfg.get("kademe_ust"), ariza)
