"""Düzlemde ölçüm için normal profilleri, dayanıklı doğru ve çember uydurma."""
from pathlib import Path
import cv2
import numpy as np


class EdgeNet:
    def __init__(self,model):
        import onnxruntime as ort
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=1
        self.net=ort.InferenceSession(str(model),sess_options=opts,providers=["CPUExecutionProvider"])

    def offsets(self,gradients):
        x=gradients/np.maximum(1e-6,gradients.sum(1,keepdims=True))
        return self.net.run(None,{'grad':np.ascontiguousarray(x,np.float32)})[0][:,0]


def at(g,xy):
    return cv2.remap(g,np.float32(xy),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def project(x,H):
    return cv2.perspectiveTransform(np.float32(x).reshape(-1,1,2),H)[:,0]


def locate(g,pts,normals,model,search):
    # Kaba konum çevresindeki en belirgin geçişe 11 örnekli pencere ortala.
    grid=np.arange(-search-5,search+6)
    curve=at(g,pts[:,None,:]+normals[:,None,:]*grid[None,:,None])
    slope=np.abs(curve[:,2:]-curve[:,:-2])
    region=slope[:,4:4+2*search+1]
    peak=np.argmax(region/(1+.035*abs(np.arange(-search,search+1))),axis=1)
    profile=np.take_along_axis(curve,peak[:,None]+np.arange(11),axis=1)
    shift=model.offsets(np.abs(np.diff(profile,axis=1)))
    ok=(region.max(1)>6)&(np.ptp(profile,axis=1)>11)&(abs(shift)<2.25)
    offset=peak-search+shift
    return pts+normals*offset[:,None],ok


def rectangle(g,item,H,model):
    init=np.float32(item['outline'])
    v=np.roll(init,-1,axis=0)-init
    sizes=np.linalg.norm(v,axis=1)
    if min(sizes)<13:
        return
    normals=v[:,::-1]*[1,-1]/sizes[:,None]
    count=64
    loc=init[:,None,:]+np.linspace(.12,.88,count)[None,:,None]*v[:,None,:]
    pts,good=locate(g,loc.reshape(-1,2),np.repeat(normals,count,0),model,min(9,max(3,round(min(sizes)*.065))))
    pts=pts.reshape(4,count,2)
    lines=[]
    residual=[]
    for i,ok in enumerate(good.reshape(4,count)):
        q=pts[i,ok]
        if len(q)<count*.55:
            return
        for _ in range(2):
            a,b,x,y=cv2.fitLine(np.float32(q),cv2.DIST_HUBER,0,.001,.001).ravel()
            n=np.float64([-b,a])
            dist=(q-[x,y])@n
            q=q[np.abs(dist)<1.1]
            if len(q)<count*.5 or abs(n@normals[i])<.99:
                return
        residual.extend(abs(dist))
        lines.append((n,n@[x,y]))
    corners=[]
    for i in range(4):
        A,B=zip(lines[i-1],lines[i])
        if abs(np.linalg.det(A))<.75:return
        corners.append(np.linalg.solve(A,B))
    if np.max(np.linalg.norm(init-corners,axis=1))>12:return
    world=project(corners,H)
    lens=np.linalg.norm(np.roll(world,-1,axis=0)-world,axis=1)
    if np.max(abs(lens[:2]-lens[2:])/np.maximum(1,lens[:2]))>.07:return
    item.update(outline=np.rint(corners).astype('i'),center=tuple(np.mean(corners,axis=0).tolist()),
                span_mm=sorted(((lens[:2]+lens[2:])/2).tolist(),reverse=True),
                edges_mm=lens.tolist(),fit_px=float(np.median(residual)))


theta=np.arange(96)*np.pi/48
dirs=np.stack((np.cos(theta),np.sin(theta)),axis=1)


def circle_fit(g,H,origin,radius,model,search):
    pts,ok=locate(g,origin+dirs*radius,dirs,model,search)
    if ok.sum()<60:return
    pts=pts[ok]
    world=project(pts,H).astype(float)
    ref=world.mean(0)
    p=world-ref
    for _ in range(3):
        A=np.column_stack((2*p,np.ones(len(p))))
        z=np.linalg.lstsq(A,(p*p).sum(1),rcond=None)[0]
        rr=np.linalg.norm(p-z[:2],axis=1)
        r=np.median(rr)
        err=abs(rr-r)
        keep=err<max(.7,2.8*np.median(err))
        if keep.sum()<53:return
        p=p[keep]
    center=ref+z[:2]
    px=project(center+r*dirs,np.linalg.inv(H))
    ellipse=cv2.fitEllipse(px)
    if (abs(np.mean(ellipse[1])/2-radius)>search+1 or
        np.linalg.norm(origin-ellipse[0])>max(2,.06*radius) or
        np.median(err)/max(.01,r)>.075):return
    return ellipse,2*float(r),float(np.median(err)*radius/max(r,.01))


def aperture(g,bg,origin,radius):
    # Merkezden çıkan ilk tutarlı geçiş. Jantın güçlü dış kenarını otomatik olarak delik sayma.
    if radius<6:return
    rr=np.arange(0,radius*.965,.5)
    rad=at(g,origin+dirs[:,None,:]*rr[None,:,None])
    prof=np.median(rad,axis=0)
    core=float(np.median(prof[:3]))
    x,y=np.rint(origin).astype(int)
    delta=abs(float(bg[y,x])-core)
    grad=np.abs(rad[:,4:]-rad[:,:-4])
    edge=abs(prof[4:]-prof[:-4])
    for i in range(2,len(edge)-1):
        if edge[i]<17 or edge[i]<max(edge[i-1],edge[i+1]):continue
        r=rr[i+2]
        if r>radius*.91 or r<2.25:continue
        strength=np.mean(grad[:,i]>max(10,.4*edge[i]))
        if strength<.72:continue
        # Zıt tonlu iç disk boşluk olabilir ancak tek bakışta delik kanıtı değildir.
        if delta>55 and (r>.36*radius or core>95):return
        if r>.5*radius:
            interior=np.median(prof[max(1,i//4):max(2,3*i//4)])
            if abs(float(bg[y,x])-interior)>52:return
            # İnce kabartma çizgisinin iki tarafında aynı malzeme devam eder.
            inside=np.median(rad[:,max(0,i-6):i],axis=1)
            outside=np.median(rad[:,i+5:i+11],axis=1)
            if np.mean(abs(outside-inside)>16)<.65:continue
        return r


def refine(g,bg,H,items,model):
    for item in items:
        if item['kind']=='rectangle':
            rectangle(g,item,H,model)
        if item['kind']!='round':continue
        origin=np.float64(item['center'])
        radius=np.mean(item['outer'][1])/2
        if radius<4.5:continue
        fitted=circle_fit(g,H,origin,radius,model,max(2,min(8,round(radius*.095))))
        if fitted:
            ellipse,diam,err=fitted
            item.update(center=ellipse[0],outer=ellipse,outer_mm=diam,fit_px=err)
            origin=np.float64(ellipse[0])
            radius=np.mean(ellipse[1])/2
        old=item.get('hole')
        guess=aperture(g,bg,origin,radius)
        item['hole']=None
        item.pop('hole_mm',None)
        if guess is not None:
            hole=circle_fit(g,H,origin,guess,model,max(1,min(3,int(guess*.12))))
            if hole and hole[1]<.92*item['outer_mm']:
                item.update(hole=hole[0],hole_mm=hole[1])
        if item['hole'] is None and old is not None:
            # Korunmuş çoklu halka kanıtı rulmanlarda düşük kontrastlı iç sınırı destekler.
            plausible=guess is not None and abs(np.mean(old[1])/2-guess)<2.
            bearing=item.get('concentric') and guess is None and np.mean(old[1])<radius*.96
            if plausible or bearing:
                from olc import diameter
                item.update(hole=old,hole_mm=diameter(old,H))


def rescue_disk(g, contour, H, model):
    """Kirli dış maskede gerçek sınırı 96 ışında ara. Uzak gölgeyi dışla."""
    x,y,w,h=cv2.boundingRect(contour)
    if min(w,h)<50 or min(w,h)<.74*max(w,h):
        return
    area=cv2.contourArea(contour)
    if not .55<area/(w*h)<.94:
        return
    origin=np.array([x+(w-1)/2,y+(h-1)/2])
    seed=(w+h)/4
    scan=np.arange(int(seed*.68),int(seed*1.24)+1)
    profiles=at(g,origin+dirs[:,None,:]*scan[None,:,None])
    grad=profiles[:,3:]-profiles[:,:-3]
    sign=1 if np.median(profiles[:,-6:])>np.median(profiles[:,:6]) else -1
    score=sign*grad
    peaks=(score>=np.roll(score,1,1))&(score>=np.roll(score,-1,1))
    peak=np.argmax(peaks & (score>=np.maximum(16,.52*score.max(1,keepdims=True))),axis=1)
    strength=grad[np.arange(len(dirs)),peak]
    good=strength*sign>16
    if good.sum()<76:return
    pts=origin+dirs*(scan[peak,None]+1.5)
    if model is not None:
        precise,ok=locate(g,pts,dirs,model,3)
        pts[ok]=precise[ok]
    plane=project(pts,H).astype(float)
    ref=plane[good].mean(0)
    p=plane-ref
    keep=good.copy()
    for _ in range(5):
        q=p[keep]
        z=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),(q*q).sum(1),rcond=None)[0]
        d=np.linalg.norm(p-z[:2],axis=1)
        r=np.median(d[keep])
        if r<1e-5:return
        err=abs(d-r)/r
        keep=good & (err<max(.019,1.35/seed,2.8*np.median(err[good])))
        if keep.sum()<65:return
    inliers=good & (err<max(.024,1.45/seed))
    if inliers.sum()<76 or min(inliers.reshape(8,-1).sum(1))<4:return
    if np.median(err[good])>max(.014,.8/seed):return
    ellipse=cv2.fitEllipse(project(ref+z[:2]+r*dirs,np.linalg.inv(H)))
    if np.linalg.norm(origin-ellipse[0])>.20*seed or not .79<np.mean(ellipse[1])/(2*seed)<1.14:return
    return dict(kind='round',center=ellipse[0],outer=ellipse,hole=None,
                outer_mm=float(2*r),radial_support=int(inliers.sum()))


def shell(image,background,contour,H):
    """Gölgenin renk kanallarına ortak etkisini ayır ve dış çemberi doğrula."""
    x,y,w,h=cv2.boundingRect(contour)
    if min(w,h)<32 or min(w,h)<.65*max(w,h):return
    origin=np.array([x+(w-1)/2,y+(h-1)/2])
    seed=(w+h)/4
    scan=np.arange(.48*seed,1.34*seed,.5)
    grid=origin+dirs[:,None,:]*scan[None,:,None]
    delta=at(image,grid)-at(background,grid)
    # Dış fondaki sabit pozlama ve beyaz ayarı farkı.
    delta-=np.median(delta[:,-4:].reshape(-1,3),axis=0)
    color=np.ptp(delta,axis=2)
    chromatic=np.median(np.max(color,axis=1))>40
    if chromatic:
        # Baskın renk yönünü kullan. Başka renkli yakın bir nesne dış sınırı sürüklemesin.
        tint=delta-delta.mean(2,keepdims=True)
        axis=np.median(tint.mean(1),axis=0)
        if np.linalg.norm(axis)<3:return
        signal=tint@(axis/np.linalg.norm(axis))
    else:
        signal=np.abs(delta.mean(2))
    strength=np.median(np.max(signal,axis=1))
    if strength<(24 if chromatic else 64):return
    level=.50*strength
    # En dıştaki kuvvetli geçiş, tek piksellik parlamaları dikkate alma.
    mask=(signal[:,1:]>level)&(signal[:,:-1]>level)
    idx=mask.shape[1]-np.argmax(mask[:,::-1],axis=1)
    rows=np.arange(len(dirs))
    idx=np.minimum(idx,len(scan)-2)
    a,b=signal[rows,idx],signal[rows,idx+1]
    ok=mask.any(1)&(a>b)&(b<=level)
    if ok.sum()<65:return
    reach=scan[idx]+.5*np.clip((a-level)/np.maximum(1,a-b),0,1)
    pts=project(origin+dirs*reach[:,None],H).astype(float)
    ref=np.median(pts[ok],axis=0)
    p=pts-ref
    keep=ok.copy()
    for _ in range(6):
        q=p[keep]
        z=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),(q*q).sum(1),rcond=None)[0]
        d=np.linalg.norm(p-z[:2],axis=1)
        r=np.median(d[keep])
        if r<1e-5:return
        err=abs(d-r)/r
        keep=ok & (err<max(.018,.9/seed,2.6*np.median(err[keep])))
        if keep.sum()<60:return
    support=ok & (err<max(.025,1.05/seed))
    if support.sum()<69 or np.count_nonzero(support.reshape(12,8).sum(1)>=4)<9:return
    if np.median(err[ok])>max(.014,.43/seed):return
    ellipse=cv2.fitEllipse(project(ref+z[:2]+r*dirs,np.linalg.inv(H)))
    if np.linalg.norm(origin-ellipse[0])>.28*seed or not .72<np.mean(ellipse[1])/(2*seed)<1.13:return
    return dict(kind='round',center=ellipse[0],outer=ellipse,hole=None,
                outer_mm=float(2*r),shell_support=int(support.sum()),color_edge=bool(chromatic))
