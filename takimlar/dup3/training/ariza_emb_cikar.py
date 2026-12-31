"""Normal ve arızalı wav klasörlerinden arıza başlığı için embedding dosyası (npz) üretir.
  python3 training/ariza_emb_cikar.py --normal klasor1 [klasor2 ...] --ariza etiket=klasorA [etiket=klasorB ...] \
      --yamnet-onnx model/emb/yamnet.onnx --cikti training/veri/ariza_egitim_emb.npz
Her klip: YAMNet kare embedding'lerinin ortalaması, L2-normalize. Test setindeki klipler bu klasörlerde OLMAMALI."""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ozellik import ses_yukle  # noqa: E402
from yamnet import Gomucu      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--normal", nargs="+", default=[]); ap.add_argument("--ariza", nargs="+", default=[])
ap.add_argument("--yamnet-onnx", default="model/emb/yamnet.onnx"); ap.add_argument("--cikti", required=True)
a = ap.parse_args()
g = Gomucu(a.yamnet_onnx)


def klasor_emb(k):
    out = []
    for p in sorted(Path(k).glob("*.wav")):
        e = g(ses_yukle(p)).mean(0); out.append(e / (np.linalg.norm(e) + 1e-9))
    return out


N = [e for k in a.normal for e in klasor_emb(k)]
F, kay = [], []
for it in a.ariza:
    et, k = it.split("=", 1); es = klasor_emb(k); F += es; kay += [et] * len(es)
np.savez_compressed(a.cikti, normal_E=np.array(N, np.float32), ariza_E=np.array(F, np.float32), ariza_kaynak=np.array(kay))
print("normal", len(N), "ariza", len(F), "->", a.cikti)
