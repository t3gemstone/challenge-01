import numpy as np, onnxruntime as rt, os, sys
from PIL import Image
S=[s.strip() for s in open('/mnt/project-files/egitim/siniflar.txt') if s.strip()]
def oku(y):
    im=np.asarray(Image.open(y).convert("RGB").resize((256,256)),dtype=np.uint8)[16:240,16:240].astype(np.float32)
    return (im/127.5-1.0).transpose(2,0,1)[None].copy()
f=sorted("test_ebru/"+x for x in os.listdir("test_ebru"))
so=rt.SessionOptions(); so.log_severity_level=3
M=sys.argv[1]
c=rt.InferenceSession(M,providers=["CPUExecutionProvider"])
T={a:rt.InferenceSession(M,providers=["TIDLExecutionProvider","CPUExecutionProvider"],provider_options=[{"artifacts_folder":a,"debug_level":0},{}],sess_options=so) for a in sys.argv[2:]}
dc=0; dt={a:0 for a in T}; ag={a:0 for a in T}
for y in f:
    g=S.index(os.path.basename(y).split('__')[0]); x=oku(y)
    pc=c.run(None,{"goruntu":x})[0][0].argmax(); dc+=pc==g
    for a,s in T.items():
        pt=s.run(None,{"goruntu":x})[0][0].argmax(); dt[a]+=pt==g; ag[a]+=pt==pc
print(f"SONUC CPU dogruluk {dc}/{len(f)}={dc/len(f):.3f}")
for a in T: print(f"SONUC {a}: dogruluk {dt[a]}/{len(f)}={dt[a]/len(f):.3f}  CPU ile uyum {ag[a]}/{len(f)}")
