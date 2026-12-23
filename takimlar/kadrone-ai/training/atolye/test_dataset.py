import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from dataset import group_dir, pairs, load_pair, letterbox

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    group=group_dir(root,"train","Parca01")
    im=Image.new("RGB",(120,60),(150,120,100))
    mask=Image.new("L",(120,60),255)
    im.save(group/"images"/"sample.png")
    try: pairs(root,"train")
    except ValueError: pass
    else: raise AssertionError("Missing mask accepted")
    mask.save(group/"masks"/"sample.png")
    assert len(pairs(root,"train"))==1
    try: group_dir(root,"test","PARCA01")
    except ValueError: pass
    else: raise AssertionError("Cross-split physical part accepted")
    x,y,roi=letterbox(*load_pair(*pairs(root,"train")[0][:2]),416)
    assert x.size==y.size==(416,416)
    assert roi==(0,104,416,208)
    assert np.asarray(y)[0,0]==0 and np.asarray(y)[200,200]==255
    Image.new("L",(120,60),123).save(group/"masks"/"sample.png")
    try: load_pair(*pairs(root,"train")[0][:2])
    except ValueError: pass
    else: raise AssertionError("Nonbinary mask accepted")
print("dataset tests passed")
