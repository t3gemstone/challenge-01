"""Yalnız eğitimde kullanılacak ek negatif ses paketi hazırlar (ör. MUSAN noise, RWTH rüzgâr).

Paket, izinli.py paketinden ayrıdır ve kalibrasyona girmez: ağırlık ve eşik seçimi yine yalnız
onaylı kalibrasyon kayıtlarından yapılır. Her dosyanın SHA-256 özeti, lisans kanıtı ve (varsa)
konuşma taraması skoru kaynak.json içinde saklanır. Konuşma skoru eşiği aşan dosya pakete girmez.

  python training/ek_negatif.py --kaynak musan_ccby --kanit "CC BY 4.0 ..." \
      --dizin <musan/noise> --hedef <VERI>/ek-musan [--konusma tarama.json --konusma-esik 0.5]

Uzun kayıtlarda (ör. MAVD sokak sesi) --konusma-parca 0.3 ile dosyanın tamamı yerine yalnız konuşma puanı
eşiği geçen 10 s parça ve iki komşusu atılır (izinli.py `haric_parcalar` ile aynı kural).

Çıktı: <hedef>/ses.pcm (0,5 s'lik int16 pencereler, 16 kHz mono) ve <hedef>/kaynak.json.
egit.py --izinli P --ek_negatif <hedef>:0.25 ile kullanılır.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

PENCERE = 8000  # 0,5 s, 16 kHz


def ozet(yol):
    h = hashlib.sha256()
    with Path(yol).open("rb") as f:
        for blok in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blok)
    return h.hexdigest()


def oku_16k(yol):
    sr, x = wavfile.read(str(yol))
    if x.ndim > 1:
        x = x[:, 0]
    if x.dtype.kind in "iu":
        x = x.astype(np.float32) / float(2 ** (8 * x.dtype.itemsize - 1))
    x = x.astype(np.float32)
    if sr != 16000:
        g = np.gcd(int(sr), 16000)
        x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    return x


def hazirla(a):
    konusma = json.loads(Path(a.konusma).read_text(encoding="utf-8")) if a.konusma else {}
    a.hedef.mkdir(parents=True, exist_ok=False)
    kayitlar, toplam, atlanan = [], 0, []
    with (a.hedef / "ses.pcm").open("xb") as out:
        for yol in sorted(Path(a.dizin).rglob("*.wav")):
            ad = yol.relative_to(a.dizin).as_posix()
            skor = konusma.get(ad)
            if a.konusma and skor is None:
                raise SystemExit(f"Konuşma taramasında yok: {ad}")
            haric = set()
            if skor is not None and a.konusma_parca is not None:
                isaret = [i for i, s in enumerate(skor) if s > a.konusma_parca]
                haric = {j for i in isaret for j in (i - 1, i, i + 1)}
            elif skor is not None and max(skor) > a.konusma_esik:
                atlanan.append(ad)
                continue
            x = oku_16k(yol)
            n = len(x) // PENCERE
            if n == 0:
                continue
            p = np.clip(np.round(x[:n * PENCERE] * 32767), -32768, 32767).astype("<i2").reshape(n, PENCERE)
            if haric:  # 10 s parça = 20 pencere
                p = p[np.array([j // 20 not in haric for j in range(n)])]
            # Neredeyse sessiz pencereler negatif örnek olarak bilgi taşımaz.
            rms = np.sqrt(np.mean((p.astype(np.float32) / 32768) ** 2, axis=1))
            p = p[rms > 10 ** (-60 / 20)]
            if not len(p):
                continue
            out.write(p.tobytes())
            kayitlar.append(dict(dosya=ad, sha256=ozet(yol), pencere=int(len(p)),
                                 konusma=None if skor is None else round(max(skor), 4),
                                 **({"haric_parcalar": sorted(haric)} if haric else {})))
            toplam += len(p)
    if not toplam:
        raise SystemExit("Pakette pencere yok")
    belge = dict(kaynak=a.kaynak, kanit=a.kanit, kullanim="yalniz_egitim_negatif", pencere=toplam,
                 **({"konusma_parca_esik": a.konusma_parca} if a.konusma_parca is not None else {}),
                 atlanan_konusma=atlanan, kayitlar=kayitlar, pcm=ozet(a.hedef / "ses.pcm"))
    (a.hedef / "kaynak.json").write_text(json.dumps(belge, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.kaynak}: {len(kayitlar)} dosya, {toplam} pencere ({toplam / 7200:.2f} saat), "
          f"konuşma nedeniyle atlanan {len(atlanan)}")


def yukle(dizin):
    """(pencereler memmap, kaynak adı, paket özeti) döndürür; ses değiştiyse durur."""
    belge_yolu = Path(dizin) / "kaynak.json"
    belge = json.loads(belge_yolu.read_text(encoding="utf-8"))
    pcm = belge_yolu.with_name("ses.pcm")
    if ozet(pcm) != belge["pcm"] or not belge.get("kanit", "").strip():
        raise SystemExit(f"Ek negatif paketi değişmiş veya kanıtsız: {dizin}")
    x = np.memmap(pcm, dtype="<i2", mode="r", shape=(belge["pencere"], PENCERE))
    return x, belge["kaynak"], ozet(belge_yolu)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", required=True, help="kısa ad, ör. musan_ccby")
    ap.add_argument("--kanit", required=True, help="lisans ve kaynak bağlantısı")
    ap.add_argument("--dizin", required=True, type=Path)
    ap.add_argument("--hedef", required=True, type=Path)
    ap.add_argument("--konusma", help="konuşma taraması JSON'u (dosya yolu -> 10 s parça skorları)")
    ap.add_argument("--konusma-esik", type=float, default=0.5)
    ap.add_argument("--konusma-parca", type=float, default=None,
                    help="dosya yerine parça düzeyinde ayıkla: bu eşiği geçen 10 s parça ve iki komşusu atılır")
    hazirla(ap.parse_args())
