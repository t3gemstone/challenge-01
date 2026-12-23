"""Class-agnostic draft masks for controlled workshop photographs.

No AI training or network is needed. Drafts are NEVER written to approved masks/.
An optional empty background image must have the same camera, size and geometry.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from scipy import ndimage as ndi
from dataset import pairs

def rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")

def border_mask(h,w,fraction=.075):
    k=max(2,round(min(h,w)*fraction))
    b=np.ones((h,w),bool); b[k:-k,k:-k]=False
    return b

def background_plane(a,border):
    h,w=a.shape[:2]
    y,x=np.mgrid[:h,:w].astype(np.float32)
    x=(x-w/2)/w; y=(y-h/2)/h
    design=np.stack([np.ones_like(x),x,y],axis=-1)
    X=design[border][::3]; Y=a[border][::3]
    keep=np.ones(len(X),bool)
    for _ in range(3):
        if keep.sum()<20: break
        coef=np.linalg.lstsq(X[keep],Y[keep],rcond=None)[0]
        residual=np.linalg.norm(Y-X@coef,axis=1)
        cutoff=max(5,float(np.quantile(residual,.80)))
        keep=residual<=cutoff
    return np.clip(design@coef,0,255)

def proposal(image,background=None,max_side=960):
    """Return full-image binary proposal + diagnostic fields. No GT is used."""
    w,h=image.size
    if min(w,h)<40: raise ValueError("Goruntu cok kucuk (min 40 piksel).")
    if background is not None and background.size != image.size:
        raise ValueError("Bos masa boyutu farkli; ayni kamera ve goruntu boyutu gerekli.")
    scale=min(1.,max_side/max(w,h))
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    a=np.asarray(image.resize((nw,nh),Image.Resampling.BILINEAR),dtype=np.float32)
    b=border_mask(nh,nw)
    method="border_color_plane"
    warnings=[]
    if background is not None:
        method="registered_empty_background"
        ref=np.asarray(background.resize((nw,nh),Image.Resampling.BILINEAR),dtype=np.float32)
        # compensate modest global illumination change estimated at image borders
        shift=np.median((a-ref)[b],axis=0)
        if np.max(np.abs(shift))>45: warnings.append("large_lighting_change")
        ref=np.clip(ref+shift,0,255)
    else:
        ref=background_plane(a,b)
    distance=np.sqrt(np.sum((a-ref)**2,axis=2))
    distance=ndi.gaussian_filter(distance,.65)
    bp=distance[b]; median=float(np.median(bp)); mad=float(np.median(np.abs(bp-median)))
    edge_noise=float(np.quantile(bp,.90))
    threshold=max(12.,median+4*max(mad,1.5),edge_noise+5.)
    if edge_noise>35: warnings.append("busy_or_misaligned_background")
    # Use two independent proposals: global background difference, and
    # local contrast to suppress smooth glare/vignetting. Rank connected
    # components by boundary evidence, with a penalty for border artifacts.
    gray=np.mean(a,axis=2)
    # color gradient, not just luminance (handles similarly bright colors)
    gradients=np.zeros(gray.shape,np.float32)
    for k in range(3):
        gx=ndi.sobel(a[:,:,k],axis=1)/8
        gy=ndi.sobel(a[:,:,k],axis=0)/8
        gradients+=gx*gx+gy*gy
    gradients=ndi.maximum_filter(np.sqrt(gradients),size=3)
    local_ref=np.stack([ndi.gaussian_filter(a[:,:,k],sigma=max(4,min(nw,nh)*.045)) for k in range(3)],axis=-1)
    local_distance=ndi.gaussian_filter(np.linalg.norm(a-local_ref,axis=2),.6)
    lb=local_distance[b]; local_threshold=max(9.,float(np.quantile(lb,.92))+3)
    min_area=max(18,int(nw*nh*.00055))

    def candidates(diff,cut,kind):
        binary=diff>cut
        binary=ndi.binary_closing(binary,iterations=1)
        labels,n=ndi.label(binary)
        sizes=np.bincount(labels.ravel())
        if sizes.size: sizes[0]=0
        ids=np.flatnonzero(sizes>=min_area)
        results=[]
        for k in ids[np.argsort(sizes[ids])[-20:]]:
            m=labels==k
            area=int(sizes[k])
            if area>nw*nh*.85: continue
            boundary=m&~ndi.binary_erosion(m)
            if not boundary.any(): continue
            ys,xs=np.nonzero(m)
            border_touch=bool(ys.min()<=3 or xs.min()<=3 or ys.max()>=nh-4 or xs.max()>=nw-4)
            edge=float(np.median(gradients[boundary]))
            edge_high=float(np.quantile(gradients[boundary],.75))
            # weak size and centre preferences, strong preference for actual sharp edges
            centre=float(np.hypot((xs.mean()-nw/2)/nw,(ys.mean()-nh/2)/nh))
            evidence=(edge+.35*edge_high)*np.clip((area/min_area)**.13,1,2.2)/(1+.9*centre)
            if border_touch: evidence*=.24
            results.append((float(evidence),m,int(area),kind,border_touch))
        return sorted(results,key=lambda z:z[0],reverse=True)

    def all_candidates(mult):
        return sorted(candidates(distance,threshold*mult,"background")+
                      candidates(local_distance,local_threshold*mult,"local_contrast"),
                      key=lambda z:z[0],reverse=True)

    ranked=all_candidates(1.)
    if ranked:
        selected=ranked[0][1]
        selected_kind=ranked[0][3]
    else:
        selected=np.zeros((nh,nw),bool); selected_kind="none"
    components=len(ranked)
    def iou(x,y):
        u=np.count_nonzero(x|y)
        return np.count_nonzero(x&y)/u if u else 0.
    # Ignore alternate proposals for the same spatial object.
    independent=[z for z in ranked[1:] if not np.any(z[1]&selected)]
    other_ratio=float(independent[0][2]/max(1,np.count_nonzero(selected))) if independent else 0.
    alternatives=[]
    for multiplier in (.82,1.22):
        alt=all_candidates(multiplier)
        alternatives.append(max((iou(selected,z[1]) for z in alt),default=0.))
    stability=min(alternatives)
    method+="/"+selected_kind
    area=float(selected.mean())
    if not selected.any(): warnings.append("no_detected_foreground")
    if area>.8: warnings.append("foreground_too_large")
    if area<.003 and selected.any(): warnings.append("foreground_small")
    if other_ratio>.25: warnings.append("multiple_candidate_components")
    # Border contacts can mean cropping or unwanted background.
    if selected.any() and (np.any(selected[:3,:]) or np.any(selected[-3:,:]) or np.any(selected[:,:3]) or np.any(selected[:,-3:])):
        warnings.append("touches_image_edge")
    if stability<.75: warnings.append("threshold_unstable")
    if not warnings: warnings.append("review_required")
    mask=Image.fromarray(np.uint8(selected)*255).resize((w,h),Image.Resampling.NEAREST)
    return mask,{"method":method,"foreground_fraction":round(area,5),"threshold_stability":round(stability,4),
                 "threshold":round(threshold,3),"candidate_components":int(components),"other_component_ratio":round(other_ratio,4),
                 "warnings":";".join(warnings)}

def overlay(image,mask,path):
    preview=image.copy(); preview.thumbnail((900,620))
    m=mask.resize(preview.size,Image.Resampling.NEAREST)
    a=np.asarray(preview,dtype=np.uint8).copy()
    region=np.asarray(m)>0
    tint=np.array([35,235,80],np.float32)
    a[region]=np.uint8(a[region].astype(np.float32)*.58+tint*.42)
    result=Image.fromarray(a,"RGB")
    path.parent.mkdir(parents=True,exist_ok=True); result.save(path,quality=90)

def run(root,split,part=None,max_side=960,overwrite=False):
    if split not in ("train","val"):
        raise ValueError("Test seti icin otomatik maske yok; elle ve fiziksel olcumle bagimsiz dogrulayin.")
    root=Path(root); rows=[]
    for ip,approved,group in pairs(root,split,require_masks=False):
        if part and group!=part.lower(): continue
        if approved.exists(): continue
        directory=ip.parent.parent
        draft=directory/"proposals"/(ip.stem+".png")
        preview=directory/"previews"/(ip.stem+".jpg")
        if draft.exists() and not overwrite: continue
        try:
            im=rgb(ip); refpath=directory/"background.png"
            reference=rgb(refpath) if refpath.exists() else None
            mask,stats=proposal(im,reference,max_side)
            draft.parent.mkdir(parents=True,exist_ok=True)
            mask.save(draft); overlay(im,mask,preview)
            rows.append({"image":ip.relative_to(root).as_posix(),"draft":draft.relative_to(root).as_posix(),
                         "status":"draft_only","sha256":hashlib.sha256(ip.read_bytes()).hexdigest(),**stats})
            print(f"{ip.name}: {stats['warnings']}",flush=True)
        except (ValueError,OSError) as exc:
            rows.append({"image":ip.relative_to(root).as_posix(),"status":"error","warnings":str(exc)})
            print(f"ERROR {ip.name}: {exc}",flush=True)
    report=root/f"automask_{split}_report.csv"
    fields=["image","draft","status","sha256","method","foreground_fraction","threshold_stability","threshold","candidate_components","other_component_ratio","warnings"]
    mode="a" if report.exists() else "w"
    with report.open(mode,encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        if mode=="w": writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} yeni islem; rapor: {report}. masks/ degistirilmedi.")
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="dataset"); p.add_argument("--split",choices=("train","val"),default="train")
    p.add_argument("--part"); p.add_argument("--max-side",type=int,default=960); p.add_argument("--overwrite",action="store_true")
    a=p.parse_args()
    if not 240<=a.max_side<=2400: p.error("max-side 240-2400")
    run(a.root,a.split,a.part,a.max_side,a.overwrite)

if __name__=="__main__": main()
