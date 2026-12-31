"""Küçük yoğun (Gemm+ReLU) autoencoder: saf numpy eğitim + ONNX dışa aktarma + çıkarım."""
import json
from pathlib import Path

import numpy as np

KATMANLAR = [320, 128, 64, 16, 64, 128, 320]  # ~100 bin parametre


class AE:
    def __init__(self, boyutlar=KATMANLAR, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [(rng.standard_normal((o, i)) * np.sqrt(2.0 / i)).astype(np.float32)
                  for i, o in zip(boyutlar[:-1], boyutlar[1:])]
        self.b = [np.zeros(o, np.float32) for o in boyutlar[1:]]
        self.mu = np.zeros(boyutlar[0], np.float32)
        self.sd = np.ones(boyutlar[0], np.float32)
        self.esik = None

    def parametre_sayisi(self):
        return sum(w.size + b.size for w, b in zip(self.W, self.b))

    # --- ileri / geri ---
    def _ileri(self, x):
        a = [x]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            z = a[-1] @ W.T + b
            a.append(np.maximum(z, 0) if k < len(self.W) - 1 else z)
        return a

    def tahmin(self, xn):
        return self._ileri(xn)[-1]

    def hata(self, ham):
        """Ham (normalize edilmemiş) yamalar -> yama başına MSE."""
        xn = (ham - self.mu) / self.sd
        return ((self.tahmin(xn) - xn) ** 2).mean(axis=1)

    def egit(self, ham, epoch=40, batch=256, lr=1e-3, seed=0, log=print):
        rng = np.random.default_rng(seed)
        self.mu = ham.mean(0).astype(np.float32)
        self.sd = (ham.std(0) + 1e-3).astype(np.float32)
        x = ((ham - self.mu) / self.sd).astype(np.float32)
        m = [np.zeros_like(p) for p in self.W + self.b]
        v = [np.zeros_like(p) for p in self.W + self.b]
        t = 0
        n = len(x)
        for ep in range(epoch):
            idx = rng.permutation(n)
            toplam = 0.0
            for s in range(0, n, batch):
                xb = x[idx[s:s + batch]]
                a = self._ileri(xb)
                d = 2.0 * (a[-1] - xb) / xb.size
                toplam += float(((a[-1] - xb) ** 2).mean()) * len(xb)
                gW, gb = [], []
                for k in range(len(self.W) - 1, -1, -1):
                    gW.insert(0, d.T @ a[k])
                    gb.insert(0, d.sum(0))
                    if k > 0:
                        d = (d @ self.W[k]) * (a[k] > 0)
                t += 1
                for j, (p, g) in enumerate(zip(self.W + self.b, gW + gb)):
                    m[j] = 0.9 * m[j] + 0.1 * g
                    v[j] = 0.999 * v[j] + 0.001 * g * g
                    mh = m[j] / (1 - 0.9 ** t)
                    vh = v[j] / (1 - 0.999 ** t)
                    p -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
            if ep % 5 == 0 or ep == epoch - 1:
                log(f"epoch {ep + 1:3d}/{epoch}  egitim MSE = {toplam / n:.4f}")

    # --- kaydet / yükle ---
    def kaydet(self, klasor):
        klasor = Path(klasor)
        klasor.mkdir(parents=True, exist_ok=True)
        np.savez(klasor / "model.npz", mu=self.mu, sd=self.sd,
                 **{f"W{i}": w for i, w in enumerate(self.W)},
                 **{f"b{i}": b for i, b in enumerate(self.b)})
        (klasor / "esik.json").write_text(json.dumps({"esik": self.esik}))

    @classmethod
    def yukle(cls, klasor):
        klasor = Path(klasor)
        z = np.load(klasor / "model.npz")
        n = len([k for k in z.files if k.startswith("W")])
        ae = cls([z["W0"].shape[1]] + [z[f"W{i}"].shape[0] for i in range(n)])
        ae.W = [z[f"W{i}"] for i in range(n)]
        ae.b = [z[f"b{i}"] for i in range(n)]
        ae.mu, ae.sd = z["mu"], z["sd"]
        p = klasor / "esik.json"
        ae.esik = json.loads(p.read_text())["esik"] if p.exists() else None
        return ae

    # --- ONNX ---
    def onnx_yaz(self, yol, batch=None):
        """Giriş: normalize EDİLMİŞ yama (N,320). batch=None -> dinamik N; sayı verilirse sabit şekil."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        N = batch if batch else "N"
        d_in, d_out = self.W[0].shape[1], self.W[-1].shape[0]
        girdi = helper.make_tensor_value_info("girdi", TensorProto.FLOAT, [N, d_in])
        cikti = helper.make_tensor_value_info("cikti", TensorProto.FLOAT, [N, d_out])
        dugumler, init, onceki = [], [], "girdi"
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            init += [numpy_helper.from_array(W, f"W{k}"), numpy_helper.from_array(b, f"b{k}")]
            son = "cikti" if k == len(self.W) - 1 else f"z{k}"
            dugumler.append(helper.make_node("Gemm", [onceki, f"W{k}", f"b{k}"], [son if k == len(self.W) - 1 else f"g{k}"], transB=1))
            if k < len(self.W) - 1:
                dugumler.append(helper.make_node("Relu", [f"g{k}"], [son]))
            onceki = son
        g = helper.make_graph(dugumler, "ses_ae", [girdi], [cikti], init)
        mdl = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        mdl.ir_version = 8
        onnx.checker.check_model(mdl)
        onnx.save(mdl, str(yol))


class Cikarim:
    """onnxruntime varsa onu, yoksa numpy'ı kullanır."""

    def __init__(self, klasor, saglayici="CPUExecutionProvider"):
        self.ae = AE.yukle(klasor)
        self.oturum = None
        onnx_yolu = Path(klasor) / "model.onnx"
        try:
            import onnxruntime as ort
            if onnx_yolu.exists():
                self.oturum = ort.InferenceSession(str(onnx_yolu), providers=[saglayici])
        except ImportError:
            pass
        self.batch = None
        if self.oturum is not None:
            sekil = self.oturum.get_inputs()[0].shape[0]
            self.batch = sekil if isinstance(sekil, int) else None

    def yama_hatalari(self, ham):
        xn = ((ham - self.ae.mu) / self.ae.sd).astype(np.float32)
        if self.oturum is None:
            y = self.ae.tahmin(xn)
        elif self.batch is None:
            y = self.oturum.run(None, {"girdi": xn})[0]
        else:  # sabit batch: sıfırla doldur
            B, n, parcalar = self.batch, len(xn), []
            for s in range(0, n, B):
                blok = xn[s:s + B]
                pad = np.zeros((B, xn.shape[1]), np.float32)
                pad[:len(blok)] = blok
                parcalar.append(self.oturum.run(None, {"girdi": pad})[0][:len(blok)])
            y = np.concatenate(parcalar)
        return ((y - xn) ** 2).mean(axis=1)
