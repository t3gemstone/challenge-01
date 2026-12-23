"""CPU-only regression tests. These are NOT real physical accuracy metrics."""
import tempfile,json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from dataset import pairs,group_dir,load_pair
from synthetic import generate,render
from automask import proposal,run
from import_workshop import import_tree

def check_iou(a,b):
    a=np.asarray(a)>0;b=np.asarray(b)>0
    return np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    syn=root/"synthetic"
    generate(syn,36,290,320,240)
    items=pairs(syn,"train")
    assert len(items)==36 and not (syn/"val").exists() and not (syn/"test").exists()
    metas=[json.loads(x) for x in (syn/"manifest.jsonl").read_text().splitlines()]
    assert len(metas)==36 and len({m['family'] for m in metas})>=6
    for ip,mp,_ in items: load_pair(ip,mp)
    for seed in range(12):
        x,y,m=render(seed,320,240); x2,y2,m2=render(seed,320,240)
        assert x.tobytes()==x2.tobytes() and y.tobytes()==y2.tobytes() and m==m2
        assert set(np.unique(np.asarray(y))).issubset({0,255})
    try: generate(syn,1,123,320,240)
    except ValueError: pass
    else: raise AssertionError("Existing dataset overwritten")

    # Clean synthetic example with a true hole, no class label required.
    im=Image.new("RGB",(320,240),(215,205,195)); bg=im.copy()
    gt=Image.new("L",im.size,0)
    d=ImageDraw.Draw(gt); d.ellipse((80,40,240,200),fill=255); d.ellipse((125,85,195,155),fill=0)
    im.paste((45,55,65),(0,0),gt)
    for reference in (None,bg):
        pred,report=proposal(im,reference)
        assert check_iou(pred,gt)>.94,report
        assert np.asarray(pred)[120,160]==0
    empty,report=proposal(bg)
    assert not np.any(np.asarray(empty)) and "no_detected_foreground" in report["warnings"]

    src=root/"workshop"; sample=src/"train"/"part01"; sample.mkdir(parents=True)
    im.save(sample/"one.png"); bg.save(sample/"background.png")
    real=root/"real"
    assert import_tree(src,real)==(1,0)
    assert import_tree(src,real)==(0,1)
    rows=run(real,"train")
    assert len(rows)==1 and rows[0]["status"]=="draft_only"
    ip,approved,_=pairs(real,"train",False)[0]
    assert not approved.exists()
    assert (ip.parent.parent/"proposals"/(ip.stem+".png")).exists()
    try: pairs(real,"train",True)
    except ValueError: pass
    else: raise AssertionError("Unapproved proposal entered training")
    try: run(real,"test")
    except ValueError: pass
    else: raise AssertionError("Independent test was auto-labeled")
    # Same photo across splits rejected by importer.
    sample=src/"val"/"part02"; sample.mkdir(parents=True); im.save(sample/"copy.png")
    try: import_tree(src,real)
    except ValueError: pass
    else: raise AssertionError("Exact duplicate across splits accepted")
print("NEW TOOL TESTS PASSED")
