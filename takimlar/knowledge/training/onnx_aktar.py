"""Eğitilmiş modeli kart için ONNX'e aktarır ve sadeleştirir.

Kullanım:
  python training/onnx_aktar.py <kontrol_noktasi.pt> [--cikti model/drone_mn10.onnx]

Giriş : "mel"    (1, 1, 128, 51) float32 log-mel (src/ozellik.py)
Çıkış : "logit"  (1, 2)  [drone yok, drone]
Model, EfficientAT'in (logit, gömme) çıktısı yerine yalnızca logit veren sade bir grafik olarak
aktarılır: squeeze-excitation blokları ve sınıflandırıcı başı Linear yerine eşdeğer 1x1 Conv ile
yazılır (Squeeze/Reshape/Gemm kalmaz); TIDL derleyicisi için daha uygundur.
Aktarımdan sonra ONNX Runtime (CPU) çıktısı PyTorch ile karşılaştırılır.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from egit import model_kur  # noqa: E402
from ozellik_torch import oz  # noqa: E402

KLASOR = Path(__file__).resolve().parents[1]


class ConvSE(nn.Module):
    """Kanal squeeze-excitation'ın TIDL dostu eşdeğeri: GAP -> 1x1 Conv -> ReLU -> 1x1 Conv -> Sigmoid -> Mul.
    EfficientAT'teki Linear katmanlarının ağırlıkları aynen taşınır (matematiksel olarak birebir aynı)."""

    def __init__(self, se):
        super().__init__()
        fc1, fc2 = se.fc1, se.fc2
        self.c1 = nn.Conv2d(fc1.in_features, fc1.out_features, 1)
        self.c2 = nn.Conv2d(fc2.in_features, fc2.out_features, 1)
        with torch.no_grad():
            self.c1.weight.copy_(fc1.weight[:, :, None, None]); self.c1.bias.copy_(fc1.bias)
            self.c2.weight.copy_(fc2.weight[:, :, None, None]); self.c2.bias.copy_(fc2.bias)

    def forward(self, x):
        s = nn.functional.adaptive_avg_pool2d(x, 1)  # ONNX: GlobalAveragePool
        return x * torch.sigmoid(self.c2(torch.relu(self.c1(s))))


class ConvBas(nn.Module):
    """MLP sınıflandırıcı başının eşdeğeri: GAP -> 1x1 Conv -> Hardswish -> 1x1 Conv -> Flatten."""

    def __init__(self, bas):
        super().__init__()
        l1, l2 = bas[2], bas[5]
        self.c1 = nn.Conv2d(l1.in_features, l1.out_features, 1)
        self.c2 = nn.Conv2d(l2.in_features, l2.out_features, 1)
        with torch.no_grad():
            self.c1.weight.copy_(l1.weight[:, :, None, None]); self.c1.bias.copy_(l1.bias)
            self.c2.weight.copy_(l2.weight[:, :, None, None]); self.c2.bias.copy_(l2.bias)

    def forward(self, x):
        x = nn.functional.adaptive_avg_pool2d(x, 1)
        return torch.flatten(self.c2(nn.functional.hardswish(self.c1(x))), 1)


def se_degistir(modul: nn.Module) -> int:
    n = 0
    for ad, alt in modul.named_children():
        if type(alt).__name__ == "ConcurrentSEBlock":
            assert len(alt.conc_se_layers) == 1 and alt.conc_se_layers[0].se_dim == [2, 3], "yalnız kanal SE"
            setattr(modul, ad, ConvSE(alt.conc_se_layers[0]))
            n += 1
        else:
            n += se_degistir(alt)
    return n


class SadeModel(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.features = m.features
        self.n_se = se_degistir(self.features)
        self.classifier = ConvBas(m.classifier)

    def forward(self, mel):
        return self.classifier(self.features(mel))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kontrol_noktasi")
    ap.add_argument("--cikti", default=str(KLASOR / "model" / "drone_mn10.onnx"))
    ap.add_argument("--opset", type=int, default=11)
    a = ap.parse_args()

    ck = torch.load(a.kontrol_noktasi, map_location="cpu", weights_only=True)
    m = model_kur(ck["model_adi"])
    m.load_state_dict(ck["agirliklar"])
    m.eval()
    x = torch.randn(1, 1, oz.N_MELS, oz.KARE_SAYISI)
    with torch.no_grad():
        beklenen = m(x)[0].reshape(1, -1).numpy()
    sade = SadeModel(m).eval()  # m'nin katmanlarını yerinde değiştirir; beklenen çıktı önceden alındı
    with torch.no_grad():
        f = float(np.abs(sade(x).numpy() - beklenen).max())
    print(f"{sade.n_se} SE bloğu conv'a çevrildi; orijinal / sade model farkı {f:.2e}")
    assert f < 1e-4

    cikti = Path(a.cikti)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(sade, x, str(cikti), opset_version=a.opset, input_names=["mel"],
                      output_names=["logit"], dynamo=False, do_constant_folding=True)
    try:
        import onnxsim
        model, tamam = onnxsim.simplify(onnx.load(str(cikti)))
        if tamam:
            onnx.save(model, str(cikti))
    except ImportError:
        print("onnxsim yok, sadeleştirme atlandı")
    onnx.checker.check_model(str(cikti))

    oturum = ort.InferenceSession(str(cikti), providers=["CPUExecutionProvider"])
    cik = oturum.run(None, {"mel": x.numpy()})[0]
    fark = float(np.abs(cik - beklenen).max())
    g = onnx.load(str(cikti)).graph
    print(f"{cikti}  ({cikti.stat().st_size / 1e6:.2f} MB), opset {a.opset}")
    print(f"PyTorch / ONNX Runtime en büyük fark: {fark:.2e}")
    print("Op dağılımı:", dict(collections.Counter(n.op_type for n in g.node)))
    assert fark < 1e-3


if __name__ == "__main__":
    main()
