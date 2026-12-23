"""Ses kayıtlarında konuşma (kişisel veri) taraması.

EfficientAT'in AudioSet ön eğitimli mn10 modeli (mn10_as_mAP_471.pt, MIT) ile her kayıt 10 saniyelik parçalara
bölünür, 32 kHz'e çevrilir ve AudioSet'in konuşma sınıfları (0-5: Speech, Male speech, Female speech,
Child speech, Conversation, Narration) için en yüksek olasılık yazılır.

  python training/konusma_tara.py --cikti tarama.json <dizin>...

Çıktı: {"<dizinin üstüne göre yol>": [parça puanları], ...}

Projede kullanılan eşikler (17 Aralık):
  * Kalibrasyon kayıtları: herhangi bir parçası 0,50'yi geçen kayıt alınmaz (Kielce: 0,30).
  * Eğitim kayıtları: 0,30'u geçen parça ve iki komşusu atılır (izinli.py `haric_parcalar`).
  * Test klipleri: klibin kendi puanı 0,30'u ya da alındığı kaydın herhangi bir parçası 0,50'yi geçerse alınmaz.
  * Ek negatif paketleri (FSD50K, MUSAN): 0,50'yi geçen dosya alınmaz (ek_negatif.py --konusma).
İşaretlenen örnekler ayrıca Whisper ile yazıya dökülerek kontrol edildi. Otomatik tarama insan dinlemesinin
yerini tutmaz.
"""
import argparse
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from efficientat import get_model  # noqa: E402

KONUSMA = [0, 1, 2, 3, 4, 5]
SR, N_FFT, WIN, HOP, N_MEL = 32000, 1024, 800, 320, 128


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dizinler", nargs="+", type=Path)
    ap.add_argument("--cikti", required=True, type=Path)
    ap.add_argument("--agirlik", type=Path,
                    default=Path(os.environ.get("VERI_DIZINI", "data")) / "agirliklar" / "mn10_as_mAP_471.pt")
    a = ap.parse_args()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    m = get_model(num_classes=527, pretrained_name=None, width_mult=1.0)
    m.load_state_dict(torch.load(a.agirlik, map_location="cpu"))
    m.eval().to(cihaz)
    mb, _ = torchaudio.compliance.kaldi.get_mel_banks(N_MEL, N_FFT, SR, 0.0, 15500.0, vtln_low=100.0,
                                                       vtln_high=-500., vtln_warp_factor=1.0)
    mb = torch.nn.functional.pad(mb, (0, 1)).to(cihaz)
    pencere = torch.hann_window(WIN, periodic=False).to(cihaz)

    def mel(x):
        x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], 1)
        s = torch.stft(x, N_FFT, hop_length=HOP, win_length=WIN, center=True, window=pencere, return_complex=True)
        return (torch.log(mb @ (s.abs() ** 2) + 1e-5) + 4.5) / 5.

    sonuc = {}
    for kok in a.dizinler:
        for yol in sorted(kok.rglob("*.wav")):
            with wave.open(str(yol)) as w:
                n, k, g, f = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
                b = np.frombuffer(w.readframes(n), {2: np.int16, 4: np.int32}[g]).reshape(-1, k)[:, 0]
            x = torchaudio.functional.resample(torch.tensor(b.astype(np.float32) / 2 ** (8 * g - 1)), f, SR)
            parca = max(1, int(np.ceil(len(x) / (10 * SR))))
            x = torch.nn.functional.pad(x, (0, parca * 10 * SR - len(x))).view(parca, 10 * SR).to(cihaz)
            puan = []
            with torch.no_grad():
                for i in range(0, parca, 32):
                    o = m(mel(x[i:i + 32])[:, None])
                    o = o[0] if isinstance(o, tuple) else o
                    puan += torch.sigmoid(o)[:, KONUSMA].max(1).values.tolist()
            sonuc[yol.relative_to(kok.parent).as_posix()] = [round(p, 4) for p in puan]
    a.cikti.write_text(json.dumps(sonuc), encoding="utf-8")
    print(f"{len(sonuc)} dosya; 0,50'yi geçen parçası olan: {sum(max(v) > 0.5 for v in sonuc.values())}")


if __name__ == "__main__":
    main()
