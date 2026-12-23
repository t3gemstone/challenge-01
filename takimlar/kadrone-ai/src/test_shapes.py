import numpy as np
import cv2
from olc import measure
from ai_maske import Segmenter
from pathlib import Path

def check():
    cv2.setNumThreads(2)
    rng=np.random.default_rng(31)
    ai=Segmenter(Path(__file__).resolve().parents[1]/'model/nesne-maske.onnx')
    b=np.full((480,640,3),168,np.uint8)
    for mode in ['ring','pair','large','square','wide','empty']:
        kinds=[]
        for i in range(12):
            f=b.copy()
            if mode in ('ring','pair','large'):
                z=140 if mode=='large' else 9
                cv2.circle(f,(280,219),z,(23,)*3,-1,cv2.LINE_AA)
                cv2.circle(f,(280,219),z//3,(168,)*3,-1,cv2.LINE_AA)
            if mode=='pair':
                cv2.circle(f,(316,219),12,(30,)*3,-1,cv2.LINE_AA)
            if mode in ('square','wide'):
                cv2.rectangle(f,(108,100),(125,117) if mode=='square' else (540,345),(25,)*3,-1)
            f=np.clip(f.astype(float)+rng.normal(0,3,f.shape)+i%5,0,255).astype('uint8')
            r=measure(f,b,np.diag([.56,.56,1]),ai)
            kinds.append(tuple(x['kind'] for x in r))
        print(mode,{k:kinds.count(k) for k in set(kinds)})
        assert all(len(k)==dict(empty=0,pair=2).get(mode,1) for k in kinds)
        assert all(all((s=='round')==(mode in ('ring','pair','large')) for s in k) for k in kinds)
if __name__=='__main__':
    check()
