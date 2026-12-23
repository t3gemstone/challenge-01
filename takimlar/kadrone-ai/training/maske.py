"""Generate paired scenes from GemMetric masks and train a compact foreground net."""
import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import onnx
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from ai_maske import WIDTH, HEIGHT, prepare


def load_sources(path):
    with ZipFile(path) as archive:
        manifest = next(n for n in archive.namelist() if n.endswith("dataset_synthetic/manifest.jsonl"))
        root = manifest.rsplit("/",1)[0]+"/"
        rows = [json.loads(line) for line in archive.read(manifest).splitlines()]
        output = []
        for row in rows:
            if row["is_empty"]:
                continue
            img = cv2.imdecode(np.frombuffer(archive.read(root+row["image"]), np.uint8), cv2.IMREAD_COLOR)
            m = cv2.imdecode(np.frombuffer(archive.read(root+row["mask"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            x,y,w,h = cv2.boundingRect(m)
            if w and h:
                output.append((img[y:y+h,x:x+w],m[y:y+h,x:x+w]))
        return output


def load_workshop_sources(root):
    from atolye.dataset import load_pair, pairs

    objects = []
    for image_path, mask_path, _ in pairs(root, "train", require_masks=False):
        if not mask_path.is_file():
            continue
        image, mask = load_pair(image_path, mask_path)
        mask = np.asarray(mask)
        x, y, w, h = cv2.boundingRect(mask)
        if w and h:
            bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            objects.append((bgr[y:y+h, x:x+w].copy(), mask[y:y+h, x:x+w].copy()))
    if not objects:
        raise ValueError("Atölye train/ bölümünde onaylı ve nesne içeren maske bulunamadı.")
    return objects


def example(rng, objects, backgrounds, hard=False):
    if rng.random() < .64:
        bg = backgrounds[int(rng.integers(len(backgrounds)))].astype(np.float32)
        if rng.random()<.5:
            bg = bg[:,::-1].copy()
    else:
        noise = rng.normal(0,9,(4,6)).astype(np.float32)
        gradient = cv2.resize(noise,(WIDTH,HEIGHT),interpolation=cv2.INTER_CUBIC)
        bg = rng.uniform(72,226) + gradient[:,:,None] + rng.uniform(-13,13,(1,1,3))
    bg = np.clip(bg + rng.uniform(-20,20),0,255)
    frame = bg * rng.uniform(.84,1.15) + rng.uniform(-14,14,(1,1,3))
    if rng.random()<.8:
        shade=cv2.resize(rng.normal(0,rng.uniform(5,25),(3,4,3)).astype(np.float32),
                         (WIDTH,HEIGHT),interpolation=cv2.INTER_CUBIC)
        frame+=shade
    label = np.zeros((HEIGHT,WIDTH),np.uint8)
    for _ in range(int(rng.choice([0,1,2,3],p=[.12,.40,.34,.14]))):
        object_image, object_mask = objects[int(rng.integers(len(objects)))]
        h,w = object_mask.shape
        long_side = int(rng.integers(8,37) if hard and rng.random()<.62 else rng.integers(10,96))
        scaled = (max(3,round(w*long_side/max(w,h))),max(3,round(h*long_side/max(w,h))))
        pattern = cv2.resize(object_image,scaled,interpolation=cv2.INTER_AREA)
        mask = cv2.resize(object_mask,scaled,interpolation=cv2.INTER_NEAREST)>127
        if rng.random()<.5:
            pattern,mask = pattern[:,::-1],mask[:,::-1]
        h,w = mask.shape
        x,y = int(rng.integers(5,WIDTH-w-5)),int(rng.integers(5,HEIGHT-h-5))
        if np.any(label[y:y+h,x:x+w] & mask):
            continue
        region = np.zeros_like(label); region[y:y+h,x:x+w] = mask
        shadow = np.roll(region,(int(rng.integers(0,5)),int(rng.integers(1,5))),axis=(0,1))
        softness = cv2.GaussianBlur(shadow.astype(np.float32),(0,0),rng.uniform(.8,2.3))
        frame -= softness[:,:,None]*rng.uniform(0,34)
        dest = frame[y:y+h,x:x+w]
        if rng.random()<(.48 if hard else .25):
            # Include low-contrast plastic with a faint colour shift and visible shadows.
            shifted = dest + rng.uniform(-24,24,(1,1,3))
            colour = .16*pattern + .84*shifted
        else:
            colour = pattern*rng.uniform(.70,1.15)+rng.uniform(-16,12)
        dest[mask] = colour[mask]
        label |= region
    if rng.random()<.5:
        frame = cv2.GaussianBlur(frame.astype(np.float32),(3,3),rng.uniform(.35,.7))
    frame = np.uint8(np.clip(frame+rng.normal(0,rng.uniform(.2,3.5),frame.shape),0,255))
    return frame,np.uint8(bg),label


def net():
    def conv(a,b,stride=1):
        return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
    class Seg(nn.Module):
        def __init__(self):
            super().__init__()
            self.full=conv(6,8)
            self.half_scale=nn.Sequential(conv(8,12,2),conv(12,12))
            self.quarter=nn.Sequential(conv(12,20,2),conv(20,20),conv(20,20))
            self.up=nn.Sequential(conv(32,12),conv(12,12))
            self.out=nn.Sequential(conv(20,8),nn.Conv2d(8,1,1))
        def forward(self,x):
            a=self.full(x); b=self.half_scale(a); c=self.quarter(b)
            b=self.up(torch.cat((nn.functional.interpolate(c,scale_factor=2.,mode="nearest"),b),1))
            return self.out(torch.cat((nn.functional.interpolate(b,scale_factor=2.,mode="nearest"),a),1))
    return Seg()


def data(seed,count,objects,backgrounds,hard=False):
    rng=np.random.default_rng(seed)
    X=np.empty((count,6,HEIGHT,WIDTH),np.float16)
    y=np.empty((count,1,HEIGHT,WIDTH),np.uint8)
    for i in range(count):
        frame,bg,mask=example(rng,objects,backgrounds,hard=hard and i%2==0)
        X[i]=prepare(frame,bg)[0]
        y[i,0]=mask
    return torch.from_numpy(X),torch.from_numpy(y)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--background",type=Path,required=True,help="Eğitim için boş masa görüntüsü")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--atolye",type=Path,help="İsteğe bağlı, onaylı train/ maskelerinin bulunduğu veri kökü")
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--count",type=int,default=1250)
    p.add_argument("--validation",type=Path)
    p.add_argument("--hard-training", action="store_true")
    p.add_argument("--hard-test", type=Path)
    args=p.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(6);torch.manual_seed(178)
    objects=load_sources(args.archive)
    order=np.random.default_rng(178).permutation(len(objects))
    train=[objects[i] for i in order[:int(len(objects)*.84)]]
    val=[objects[i] for i in order[int(len(objects)*.84):]]
    workshop = load_workshop_sources(args.atolye) if args.atolye else []
    train.extend(workshop)
    original=cv2.imdecode(np.fromfile(args.background,dtype=np.uint8),cv2.IMREAD_COLOR)
    if original is None:
        p.error("Boş masa görüntüsü okunamadı.")
    bg=[cv2.resize(original,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)]
    X,y=data(281,args.count,train,bg,args.hard_training)
    V,z=data(736,140,val,bg)
    test_rng=np.random.default_rng(843)
    if args.validation:
        frames,empty,masks=zip(*(example(test_rng,val,bg) for _ in range(120)))
        np.savez_compressed(args.validation,frames=frames,backgrounds=empty,masks=masks)
    if args.hard_test:
        rng=np.random.default_rng(1973)
        frames,empty,masks=zip(*(example(rng,val,bg,hard=True) for _ in range(120)))
        np.savez_compressed(args.hard_test,frames=frames,backgrounds=empty,masks=masks)
    model=net()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    best=-1
    args.output.mkdir(parents=True,exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for order in torch.randperm(len(X)).split(20):
            a,b=X[order].float(),y[order].float()
            opt.zero_grad()
            prediction=model(a)
            prob=prediction.sigmoid()
            dice=(2*(prob*b).sum()+1)/(prob.sum()+b.sum()+1)
            loss=nn.functional.binary_cross_entropy_with_logits(prediction,b,pos_weight=torch.tensor(2.0))+.65*(1-dice)
            loss.backward();opt.step()
        model.eval()
        with torch.inference_mode():
            out=torch.cat([model(a.float()) for a in V.split(20)])
            mask=out>0
            truth=z.bool()
            iou=float(((mask&truth).sum()/(mask|truth).sum()))
        print(f"epoch={epoch+1} synthetic_val_iou={iou:.4f}",flush=True)
        if iou > best:
            best=iou
            checkpoint={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(checkpoint);model.eval()
    outfile=args.output/"nesne-maske.onnx"
    torch.onnx.export(model,torch.zeros((1,6,HEIGHT,WIDTH)),outfile,
                      input_names=["image"],output_names=["logits"],opset_version=13,dynamo=False)
    m=onnx.load(outfile);m.ir_version=8;onnx.checker.check_model(m);onnx.save(m,outfile)
    report = {"training_scenes":args.count,
        "validation_scenes":140,"source_objects_train":len(train),"source_objects_holdout":len(val),
        "epochs":args.epochs,"validation_iou":best,"lighting_augmentation":True,
        "hard_training":args.hard_training}
    if args.atolye:
        report["source_objects_workshop_train"] = len(workshop)
    (args.output/"egitim.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
