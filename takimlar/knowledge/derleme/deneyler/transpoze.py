"""Modeli girdisi (1,1,51,128) olacak şekilde çevirir: her Conv çekirdeği, adımı, dolgusu ve genişlemesi
yükseklik/genişlik eksenleri arasında takas edilir. Ağdaki diğer işlemler (HardSigmoid, Mul, Relu, Add,
GlobalAveragePool, Sigmoid, Flatten) eksenden bağımsızdır; çıktı matematiksel olarak aynıdır.
python3 transpoze.py giris.onnx cikis.onnx"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as rt

src, dst = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
izinli = {"Conv", "HardSigmoid", "Mul", "Relu", "Add", "GlobalAveragePool", "Sigmoid", "Flatten"}
assert {n.op_type for n in g.node} <= izinli, {n.op_type for n in g.node} - izinli
init = {i.name: i for i in g.initializer}
kullanim = {}
for n in g.node:
    for x in n.input:
        kullanim[x] = kullanim.get(x, 0) + 1

d = g.input[0].type.tensor_type.shape.dim
d[2].dim_value, d[3].dim_value = d[3].dim_value, d[2].dim_value

for n in g.node:
    if n.op_type != "Conv":
        continue
    w = n.input[1]
    assert kullanim[w] == 1, f"paylaşılan ağırlık {w}"
    W = numpy_helper.to_array(init[w])
    init[w].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(W.transpose(0, 1, 3, 2)), w))
    for a in n.attribute:
        if a.name in ("kernel_shape", "strides", "dilations"):
            v = list(a.ints)
            a.ints[:] = [v[1], v[0]]
        elif a.name == "pads":
            hb, wb, he, we = a.ints
            a.ints[:] = [wb, hb, we, he]
        elif a.name == "auto_pad":
            assert a.s in (b"NOTSET", b""), a.s

# Ara tensör şekil bilgisi eski düzene göreydi; sil, yeniden çıkar.
del g.value_info[:]
m = onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
onnx.save(m, dst)

x = np.random.default_rng(0).standard_normal((8, 1, 128, 51)).astype(np.float32)
a = rt.InferenceSession(src, providers=["CPUExecutionProvider"])
b = rt.InferenceSession(dst, providers=["CPUExecutionProvider"])
ya = np.concatenate([a.run(None, {"mel": x[i:i + 1]})[0] for i in range(8)])
yb = np.concatenate([b.run(None, {"mel": x[i:i + 1].transpose(0, 1, 3, 2).copy()})[0] for i in range(8)])
print("en buyuk logit farki", float(np.abs(ya - yb).max()))
