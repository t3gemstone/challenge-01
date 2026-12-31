"""Arızalı + normal embedding'lerle gözetimli arıza başlığını eğitir ve bir modele ekler.
Kullanım: python3 training/egit_ariza_baslik.py --model model --cikti model_hibrit --veri training/veri/ariza_egitim_emb.npz
Veri (npz): normal_E, ariza_E (L2-normalize YAMNet embedding, klip ortalaması). Eğitim normallerine ayrıca modelin
emb bankasından örnek eklenir. Jüri/test klipleri eğitime GİRMEZ."""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ariza_baslik import ArizaBaslik  # noqa: E402


def nz(x):
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="model"); ap.add_argument("--cikti", default="model_hibrit")
ap.add_argument("--veri", default="training/veri/ariza_egitim_emb.npz")
ap.add_argument("--banka-ornek", type=int, default=600); ap.add_argument("--C", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
d = np.load(a.veri)
bank = np.load(Path(a.model) / "emb" / "emb.npz")["banka"]
N = np.concatenate([nz(bank[rng.choice(len(bank), min(a.banka_ornek, len(bank)), replace=False)]), nz(d["normal_E"])])
F = nz(d["ariza_E"])
i = rng.permutation(len(N)); k = int(len(N) * 0.75)
Ntr, Nva = N[i[:k]], N[i[k:]]                      # normallerin %25'i eşik için ayrılır
lr = LogisticRegression(C=a.C, max_iter=4000, class_weight="balanced").fit(
    np.r_[Ntr, F], np.r_[np.zeros(len(Ntr)), np.ones(len(F))])
vs = lr.decision_function(Nva)
bas = ArizaBaslik(lr.coef_[0], lr.intercept_[0], vs.mean(), np.percentile(vs, 99))
shutil.copytree(a.model, a.cikti, dirs_exist_ok=True)
bas.kaydet(Path(a.cikti) / "ariza")
print(f"normal {len(N)} (egitim {len(Ntr)}, esik {len(Nva)}), ariza {len(F)} -> {a.cikti}/ariza/ariza.npz")
