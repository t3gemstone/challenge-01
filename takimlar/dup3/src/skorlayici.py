"""Model klasörüne göre doğru skorlayıcıyı döndürür (emb.json varsa YAMNet+embedding, yoksa autoencoder)."""
from pathlib import Path

from model import Cikarim
from skor import klip_skoru


class AESkor:
    def __init__(self, klasor, saglayici):
        self.cik = Cikarim(klasor, saglayici)
        self.esik = self.cik.ae.esik

    def skor(self, x):
        return klip_skoru(self.cik, x)


def yukle(klasor, saglayici="CPUExecutionProvider"):
    if (Path(klasor) / "birlesik.json").exists():
        from birlesik import Birlesik
        return Birlesik.yukle(klasor, saglayici)
    if (Path(klasor) / "emb.json").exists():
        from emb_skor import EmbSkor
        return EmbSkor.yukle(klasor, saglayici=saglayici)
    return AESkor(klasor, saglayici)
