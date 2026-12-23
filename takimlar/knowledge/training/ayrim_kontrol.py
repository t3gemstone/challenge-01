"""Yerel oturumlardaki birebir aynı PCM parçalarının bölümler arasında tekrarını tarar."""
import hashlib
import wave
from collections import Counter
from kayitlar import kayitlari_listele


def tara():
    sessiz = bytes(16000)
    dizin, bulunan, sayilar = {}, set(), Counter()
    for k in kayitlari_listele():
        if k.kullanim not in ("egitim", "kalibrasyon", "test"):
            continue
        with wave.open(str(k.yol), "rb") as f:
            if f.getparams()[:3] != (1, 2, 16000):
                raise SystemExit(f"Beklenmeyen WAV biçimi: {k.yol.name}")
            sayilar[k.kullanim] += 1
            # Yarım saniyelik ızgarada her saniyeyi tara. Sessiz bloklar kanıt sayılmaz.
            sol = f.readframes(8000)
            while len(sag := f.readframes(8000)) == 16000:
                if sol != sessiz or sag != sessiz:
                    anahtar = hashlib.sha256(sol + sag).digest()
                    eski = dizin.setdefault(anahtar, k)
                    if eski.kullanim != k.kullanim:
                        bulunan.add((eski.yol.name, k.yol.name))
                sol = sag
    print("Kayıt sayıları", dict(sayilar))
    if len(sayilar) != 3:
        raise SystemExit("Eksik bölüm var")
    for a, b in sorted(bulunan):
        print("Ortak PCM", a, b)
    if bulunan:
        raise SystemExit(f"{len(bulunan)} çift incelenmeli")
    print("Bölümler arası aynı PCM bloğu bulunmadı. Yakın kopyalar ayrıca incelenmeli.")


if __name__ == "__main__":
    tara()
