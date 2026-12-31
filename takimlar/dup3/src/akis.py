"""Canlı akış için YAMNet önbelleği. Kayan pencerede (örn. 5 sn pencere, 1 sn adım) ses %80 tekrar eder;
YAMNet çerçeveleri (0.975 sn, 0.48 sn adım) mutlak örnek konumuna göre hizalanır ve yalnızca YENİ çerçeveler hesaplanır.
Pencere skoru Birlesik.skor ile aynı kuralı kullanır (kademeli karar dahil)."""
import numpy as np

HOP = 7680     # 0.48 sn
PENCERE = 15600  # 0.975 sn


class Akis:
    def __init__(self, birlesik):
        self.b = birlesik
        self.onbellek = {}      # çerçeve no -> kare kNN skoru
        self.emb_onbellek = {}  # çerçeve no -> embedding (arıza başlığı için)
        self.son_emb = None
        self.hesaplanan = 0     # YAMNet ile hesaplanan çerçeve sayısı (ölçüm için)

    def _emb_skoru(self, tampon, bas):
        """tampon: pencere sesi, bas: tamponun mutlak başlangıç örneği. Pencere içindeki çerçevelerin ortalama skoru."""
        k0 = -(-bas // HOP)                              # pencerede tam sığan ilk çerçeve
        k1 = (bas + len(tampon) - PENCERE) // HOP        # son çerçeve
        if k1 < k0:
            return None
        eksik = [k for k in range(k0, k1 + 1) if k not in self.onbellek]
        if eksik:
            ilk, son = eksik[0], eksik[-1]
            parca = tampon[ilk * HOP - bas: son * HOP + PENCERE - bas]
            emb = self.b.emb.gomucu(parca)
            sk = self.b.emb.kare_skorlari(emb)
            for i, k in enumerate(range(ilk, son + 1)):
                if i < len(sk):
                    self.onbellek[k] = float(sk[i])
                    self.emb_onbellek[k] = emb[i]
            self.hesaplanan += len(eksik)
        for k in [k for k in self.onbellek if k < k0]:
            del self.onbellek[k]
            self.emb_onbellek.pop(k, None)
        v = [self.onbellek[k] for k in range(k0, k1 + 1) if k in self.onbellek]
        self.son_emb = (np.stack([self.emb_onbellek[k] for k in range(k0, k1 + 1) if k in self.emb_onbellek])
                        if v else None)
        return float(np.mean(v)) if v else None

    def skor(self, tampon, bas):
        b = self.b
        b.toplam += 1
        a = b.ae.skor(tampon) / b.ae.esik
        if not b.karar_gerekli_mi(a):
            return float(a)
        e = self._emb_skoru(tampon, bas)
        if e is None:
            return float(a)
        b.yamnet_cagri += 1
        e /= b.emb.esik
        if getattr(b, "ariza", None) is not None and self.son_emb is not None:
            return float(max(a, e, b.ariza.oran(self.son_emb)))
        return float(max(a, e) if b.kural == "max" else (a + e) / 2)
