"""Sentetik kenar profilleriyle piksel altı sınır regresyonu. Kamera verisi gerekmez."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto
from scipy.special import ndtr


def data(seed,n):
    r=np.random.default_rng(seed)
    def rand(lo,hi):
        return r.uniform(lo,hi,(n,1))
    x=np.arange(-5,6)[None,:]
    y=rand(-2.2,2.2)
    sigma=rand(.45,1.65)
    direction=r.choice([-1,1],(n,1))
    # Bulanık ana kenar, eğimli zemin, ikinci zayıf geçiş ve sensör gürültüsü.
    edge=ndtr((x-y)/sigma)
    shadow=rand(-.26,.32)*ndtr((x-y-direction*rand(1.8,5))/rand(.8,2.8))
    intensity=edge+shadow+rand(-.016,.016)*x+rand(.002,.062)*r.standard_normal((n,11))
    grad=np.abs(np.diff(intensity,axis=1))
    return (grad/np.maximum(.01,grad.sum(1,keepdims=True))).astype('f'),y.astype('f')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path('yeni-model'))
    out=p.parse_args().output
    out.mkdir(parents=True,exist_ok=True)
    t=perf_counter()
    rng=np.random.default_rng(604)
    X,Y=data(917,48000)
    V,T=data(918,6000)
    a,b,c,d=[np.float32(x) for x in (rng.normal(0,.35,(10,32)),np.full(32,.08),rng.normal(0,.25,(32,1)),np.zeros(1))]
    weights=[a,b,c,d]
    m=[np.zeros_like(w) for w in weights]
    v=[np.zeros_like(w) for w in weights]
    step=0
    best=np.inf
    for epoch in range(24):
        for idx in np.array_split(rng.permutation(len(X)),150):
            x,y=X[idx],Y[idx]
            z=np.maximum(x@a+b,0)
            g=np.clip(z@c+d-y,-.35,.35)/len(idx)
            f=(g@c.T)*(z>0)
            step+=1
            for j,dw in enumerate([x.T@f,f.sum(0),z.T@g,g.sum(0)]):
                m[j]=.9*m[j]+.1*dw
                v[j]=.999*v[j]+.001*dw**2
                weights[j]-=(.005 if epoch<16 else .001)*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        loss=float(np.mean(abs(np.maximum(V@a+b,0)@c+d-T)))
        if loss<best:
            best=loss
            saved=[w.copy() for w in weights]
    nodes=[h.make_node('Gemm',['grad','w1','b1'],['z']),h.make_node('Relu',['z'],['r']),
           h.make_node('Gemm',['r','w2','b2'],['shift'])]
    def tensor(name,k):
        return h.make_tensor_value_info(name,TensorProto.FLOAT,['N',k])
    graph=h.make_graph(nodes,'edge_position',[tensor('grad',10)],[tensor('shift',1)],
                       [numpy_helper.from_array(w,name) for w,name in zip(saved,['w1','b1','w2','b2'])])
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',13)],ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model,out/'kenar.onnx')
    report=dict(n_train=len(X),n_validation=len(V),epochs=24,mae_px=best,
                peak_mae_px=float(abs(np.argmax(V,axis=1)-4.5-T[:,0]).mean()),
                elapsed_s=round(perf_counter()-t,2))
    (out/'kenar.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)

if __name__=='__main__':
    main()
