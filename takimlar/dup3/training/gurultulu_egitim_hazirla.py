import wave, shutil
from pathlib import Path
import numpy as np
rng = np.random.default_rng(1)
def oku(p):
    with wave.open(str(p)) as w:
        assert w.getframerate()==16000, (p, w.getframerate())
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
        return x.reshape(-1, w.getnchannels()).mean(1)
def yaz(p, x):
    x = np.clip(x, -32768, 32767).astype(np.int16)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes())
G = Path("GURULTU_KLASORU")
gur = [oku(p)[:180*16000] for p in sorted(G.glob("*.wav"))]
def karistir(x, snr):
    g = gur[rng.integers(0, len(gur))]; b = rng.integers(0, len(g)-len(x)); gg = g[b:b+len(x)]
    return x + gg*np.sqrt((np.mean(x**2)+1e-9)/(np.mean(gg**2)+1e-9)/10**(snr/10))
d = Path("egitim_son"); shutil.rmtree(d, ignore_errors=True); d.mkdir()
src = [("o", p) for p in sorted(Path("veri_all/egitim/normal").glob("*.wav"))] + \
      [("t", p) for p in sorted(Path("veri_telefon/egitim/normal").glob("*.wav"))]
for k, p in src:
    x = oku(p); yaz(d/f"{k}_{p.name}", x)
    for s in (12, 6): yaz(d/f"{k}_g{s}_{p.name}", karistir(x, s))
print(len(list(d.glob("*.wav"))))
