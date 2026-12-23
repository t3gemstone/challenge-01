"""GemMetric: reproducible, procedural training-only images and exact binary masks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from dataset import group_dir

FAMILIES = ("plate", "washer", "hex_nut", "bracket", "gear", "triangle",
            "bolt", "slotted_plate", "irregular", "ellipse", "l_shape", "multi_hole")
MATERIALS = ("steel", "brushed_metal", "dark_metal", "plastic", "wood", "rust")

def poly(draw, points, fill=255):
    draw.polygon([(round(x),round(y)) for x,y in points], fill=fill)

def radial(cx,cy, radii, phase=0):
    n=len(radii)
    return [(cx+r*np.cos(phase+2*np.pi*i/n), cy+r*np.sin(phase+2*np.pi*i/n)) for i,r in enumerate(radii)]

def rounded(draw, bounds, radius, fill=255):
    draw.rounded_rectangle(tuple(map(round,bounds)), radius=round(radius), fill=fill)

def ellipse(draw,cx,cy,rx,ry,fill=255):
    draw.ellipse((round(cx-rx),round(cy-ry),round(cx+rx),round(cy+ry)),fill=fill)

def make_shape(rng, family, side=420):
    m=Image.new("L",(side,side),0); d=ImageDraw.Draw(m)
    c=side/2; r=side*rng.uniform(.30,.43)
    w=r*rng.uniform(.85,1.1); h=r*rng.uniform(.32,.8)
    if family in ("plate","slotted_plate","multi_hole"):
        rounded(d,(c-w,c-h,c+w,c+h),r*rng.uniform(.015,.16))
        if family=="slotted_plate":
            rounded(d,(c-w*.60,c-h*.25,c+w*.60,c+h*.25),h*.25,0)
        elif family=="multi_hole":
            for x,y in [(-.68,-.55),(.68,-.55),(-.68,.55),(.68,.55)]:
                ellipse(d,c+w*x,c+h*y,min(w,h)*.13,min(w,h)*.13,0)
    elif family=="washer":
        ellipse(d,c,c,r,r)
        ir=r*rng.uniform(.25,.72); ellipse(d,c,c,ir,ir,0)
    elif family=="hex_nut":
        poly(d,radial(c,c,[r]*6,np.pi/6))
        ir=r*rng.uniform(.28,.55); ellipse(d,c,c,ir,ir,0)
    elif family=="gear":
        teeth=int(rng.integers(8,18)); radii=[]
        for _ in range(teeth): radii.extend([.84*r,r,r,.84*r])
        poly(d,radial(c,c,radii))
        ir=r*rng.uniform(.17,.42); ellipse(d,c,c,ir,ir,0)
    elif family=="triangle":
        poly(d,radial(c,c,[r]*3,-np.pi/2))
    elif family=="ellipse":
        ellipse(d,c,c,r,r*rng.uniform(.34,.82))
    elif family in ("bracket","l_shape"):
        thickness=r*rng.uniform(.34,.7)
        poly(d,[(c-r,c-r),(c+r,c-r),(c+r,c-r+thickness),(c-r+thickness,c-r+thickness),(c-r+thickness,c+r),(c-r,c+r)])
        if family=="bracket":
            for x,y in [(c+r*.55,c-r+thickness/2),(c-r+thickness/2,c+r*.55)]:
                ellipse(d,x,y,thickness*.20,thickness*.20,0)
    elif family=="bolt":
        shaft=r*rng.uniform(.10,.19)
        rounded(d,(c-r*.9,c-shaft,c+r*.95,c+shaft),shaft*.3)
        rounded(d,(c-r,c-r*.29,c-r*.62,c+r*.29),r*.045)
        # slight thread silhouette variation
        for x in np.linspace(c+r*.18,c+r*.90,7):
            poly(d,[(x-shaft*.25,c-shaft),(x,c-shaft*1.18),(x+shaft*.25,c-shaft)])
            poly(d,[(x-shaft*.25,c+shaft),(x,c+shaft*1.18),(x+shaft*.25,c+shaft)])
    else:
        n=int(rng.integers(5,11))
        poly(d,radial(c,c,r*rng.uniform(.53,1.,n),rng.uniform(0,6.28)))
        if rng.random()<.4: ellipse(d,c,c,r*.16,r*.16,0)
    # A mild affine foreshortening plus arbitrary in-plane rotation.
    m=m.resize((side,max(1,round(side*rng.uniform(.72,1.0)))),Image.Resampling.NEAREST)
    m=m.rotate(float(rng.uniform(0,360)),expand=True,resample=Image.Resampling.NEAREST)
    bbox=m.getbbox()
    return m.crop(bbox) if bbox else m

def smooth_noise(rng,w,h,coarse=14):
    a=rng.integers(0,256,(coarse,coarse),dtype=np.uint8)
    return np.asarray(Image.fromarray(a).resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)/127.5-1

def render(seed, width=640, height=480, empty_probability=.06):
    rng=np.random.default_rng(seed); w,h=width,height
    xx=np.linspace(-1,1,w,dtype=np.float32)[None,:]
    yy=np.linspace(-1,1,h,dtype=np.float32)[:,None]
    base=np.array(rng.choice([50,85,120,165,205,235])+rng.uniform(-22,22,3),np.float32)
    background_type=str(rng.choice(["plain","workbench","wood","metal","rubber"]))
    g=rng.uniform(-22,22)*xx+rng.uniform(-24,24)*yy
    tex=smooth_noise(rng,w,h,coarse=12)*rng.uniform(4,17)
    if background_type=="wood":
        tex+=np.sin(yy*rng.uniform(20,95)+smooth_noise(rng,w,h,coarse=7)*4)*rng.uniform(4,13)
        base=base*.65+np.array([135,91,51],np.float32)*.35
    elif background_type=="metal":
        tex+=np.sin(yy*rng.uniform(100,250))*rng.uniform(2,8)
    elif background_type=="rubber":
        tex+=np.sin(xx*90)*np.sin(yy*90)*5
    noise=rng.normal(0,rng.uniform(1.4,5.0),(h,w)).astype(np.float32)
    bg=np.clip(base[None,None,:]+(g+tex+noise)[:,:,None],0,255)
    mask=Image.new("L",(w,h),0)
    family="empty"; material="none"
    if rng.random()>=empty_probability:
        family=str(rng.choice(FAMILIES)); material=str(rng.choice(MATERIALS))
        shape=make_shape(rng,family)
        max_w=w*rng.uniform(.18,.82); max_h=h*rng.uniform(.23,.82)
        scale=min(max_w/shape.width,max_h/shape.height)
        sw,sh=max(4,round(shape.width*scale)),max(4,round(shape.height*scale))
        shape=shape.resize((sw,sh),Image.Resampling.NEAREST)
        margin=max(4,round(min(w,h)*.015))
        x=int(rng.integers(margin,max(margin+1,w-sw-margin+1)))
        y=int(rng.integers(margin,max(margin+1,h-sh-margin+1)))
        mask.paste(shape,(x,y))
        # shadow is background, not part of target mask
        shadow=Image.new("L",(w,h),0); shadow.paste(shape,(x+int(rng.integers(-8,17)),y+int(rng.integers(3,20))))
        shad=np.asarray(shadow.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(2,8)))),dtype=np.float32)/255
        bg*=1-shad[:,:,None]*rng.uniform(.12,.48)
        if material in ("steel","brushed_metal"):
            col=np.full(3,rng.uniform(115,226),np.float32)+rng.uniform(-12,12,3)
        elif material=="dark_metal": col=np.full(3,rng.uniform(28,100),np.float32)+rng.uniform(-12,12,3)
        elif material=="wood": col=np.array([165,120,75],np.float32)+rng.uniform(-30,30,3)
        elif material=="rust": col=np.array([140,76,43],np.float32)+rng.uniform(-25,25,3)
        else: col=rng.uniform(20,235,3).astype(np.float32)
        # occasionally close chromatic contrast
        if rng.random()<.18: col=np.clip(base+rng.uniform(-35,35,3),0,255)
        mat=smooth_noise(rng,w,h,coarse=22)*rng.uniform(5,22)+rng.normal(0,2.5,(h,w))
        if material in ("steel","brushed_metal","dark_metal"):
            mat+=rng.uniform(12,50)*np.exp(-((xx+rng.uniform(-.8,.8)+yy*.35)/rng.uniform(.12,.3))**2)
            mat+=np.sin(xx*rng.uniform(40,150))*rng.uniform(1,6)
        if material in ("wood","rust"): mat+=smooth_noise(rng,w,h,coarse=40)*12
        fg=np.clip(col[None,None,:]+(mat+g*.36)[:,:,None],0,255)
        a=np.asarray(mask,dtype=np.float32)/255
        bg=bg*(1-a[:,:,None])+fg*a[:,:,None]
    output=Image.fromarray(np.uint8(np.clip(bg,0,255)),"RGB")
    if rng.random()<.22: output=output.filter(ImageFilter.GaussianBlur(float(rng.uniform(.3,1.2))))
    return output,mask,{"family":family,"material":material,"background":background_type,"seed":int(seed),
                        "width":w,"height":h,"origin":"procedural_synthetic","is_empty":family=="empty"}

def generate(root,count,seed,width,height):
    root=Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Sentetik cikis bos olmali. Yeni klasor secin; mevcut veri degistirilmedi.")
    group=group_dir(root,"train","synthetic-v1")
    manifest=root/"manifest.jsonl"
    with manifest.open("w",encoding="utf-8") as f:
        for i in range(count):
            current_seed=seed+i
            im,mask,meta=render(current_seed,width,height)
            name=f"syn_{i:06d}"
            ip=group/"images"/(name+".jpg"); mp=group/"masks"/(name+".png")
            im.save(ip,quality=91,subsampling=0); mask.save(mp)
            meta.update({"image":ip.relative_to(root).as_posix(),"mask":mp.relative_to(root).as_posix(),
                         "image_sha256":hashlib.sha256(ip.read_bytes()).hexdigest(),"mask_sha256":hashlib.sha256(mp.read_bytes()).hexdigest()})
            f.write(json.dumps(meta,ensure_ascii=False)+"\n")
            if (i+1)%100==0 or i+1==count: print(f"{i+1}/{count}",flush=True)
    (root/"generation.json").write_text(json.dumps({"generator":"GemMetric Synthetic v1","count":count,"seed":seed,
        "width":width,"height":height,"purpose":"training only; not real camera data or physical dimensional ground truth",
        "source":"procedural original geometry; no third-party images"},indent=2),encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="dataset_synthetic"); p.add_argument("--count",type=int,default=1000)
    p.add_argument("--seed",type=int,default=20261217); p.add_argument("--width",type=int,default=640); p.add_argument("--height",type=int,default=480)
    a=p.parse_args()
    if not 1<=a.count<=100000 or not 128<=a.width<=1920 or not 128<=a.height<=1920 or a.seed<0:
        p.error("count 1-100000; width/height 128-1920; seed >=0")
    generate(a.root,a.count,a.seed,a.width,a.height)

if __name__=="__main__": main()
