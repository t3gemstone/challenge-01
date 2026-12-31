"""Motor (PCB mikrofon) kayıtlarını 10 sn'lik kliplere böler.
Normal (n*): klip 0-19 eğitim, 20-21 atlanır (sızıntı payı), 22-29 test.  Arızalı (b1,b2,b3): hepsi test.
python3 training/motor_hazirla.py --kaynak <wav klasörü> --cikti veri_motor
"""
import argparse, wave
from pathlib import Path
import numpy as np

def oku(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)

def yaz(p, x):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes())

ap = argparse.ArgumentParser()
ap.add_argument("--kaynak", required=True); ap.add_argument("--cikti", default="veri_motor")
ap.add_argument("--abn-klip", type=int, default=30, help="arızalı dosya başına klip")
a = ap.parse_args()
c = Path(a.cikti)
for d in ["egitim/normal", "test-seti/ses/normal", "test-seti/ses/abnormal"]:
    (c / d).mkdir(parents=True, exist_ok=True)
N = 160000
for p in sorted(Path(a.kaynak).glob("*.wav")):
    x = oku(p); k = len(x) // N; ad = p.stem.replace("10m_01", "").replace("10m", "")
    if ad.startswith("n"):
        for i in range(k):
            if i < 20: yaz(c / "egitim/normal" / f"{ad}_{i:02d}.wav", x[i*N:(i+1)*N])
            elif i >= 22: yaz(c / "test-seti/ses/normal" / f"Normal_{ad}_{i:02d}.wav", x[i*N:(i+1)*N])
    else:
        for i in range(min(k, a.abn_klip)):
            yaz(c / "test-seti/ses/abnormal" / f"Ariza_{ad}_{i:02d}.wav", x[i*N:(i+1)*N])
for d in ["egitim/normal", "test-seti/ses/normal", "test-seti/ses/abnormal"]:
    print(d, len(list((c / d).glob("*.wav"))))
