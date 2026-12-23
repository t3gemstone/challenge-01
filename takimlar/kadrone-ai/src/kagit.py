"""Düşük kontrastlı A4 için renk ayrımı ve çift ölçekli kenar denetimi."""
import cv2
import numpy as np
from referans import order_corners

def profiles(frame,a,b,scale):
    v=b-a
    normal=np.array([-v[1],v[0]])/np.linalg.norm(v)
    p=a+np.linspace(.06,.94,240)[:,None]*v
    q=p[:,None,:]+np.arange(-15,16)[None,:,None]*normal*scale
    samples=cv2.remap(frame,q.astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    samples=cv2.GaussianBlur(samples.astype('f'),(9,3),1.7,sigmaY=.8)
    # Sabit renk yönü, aynı doğrultudaki rastgele parlama ve desenleri bastırır.
    delta=np.median(samples[:,-3:].mean(1)-samples[:,:3].mean(1),axis=0)
    norm=np.linalg.norm(delta)
    projection=samples@(delta/max(norm,.001))
    def locate(w):
        diff=projection[:,2*w:]-projection[:,:-2*w]
        i=diff[:,1:-1].argmax(1)+1
        a,b,c=diff[np.arange(len(p))[:,None],i[:,None]+np.arange(-1,2)].T
        peak=i+w-15+.5*(c-a)/np.maximum(2*b-a-c,.001)
        return peak,b
    r1,s1=locate(3)
    r2,s2=locate(5)
    peak=(r1+r2)/2
    good=(norm>6)&(s1>4)&(s2>5)&(abs(r1-r2)<2.3)&(abs(peak)<10)
    return p+normal*peak[:,None]*scale,good

def supported(good):
    return good.sum()>=180 and all(chunk.sum()>=30 for chunk in np.split(good,4))

def color_seed(frame):
    h,w=frame.shape[:2]
    scale=min(1,800/w)
    work=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else frame
    b,g,r=cv2.split(work.astype('f'))
    candidates=[]
    for z in (b-r,g-.5*(b+r),cv2.cvtColor(work,cv2.COLOR_BGR2GRAY).astype('f')):
        z=cv2.GaussianBlur(z,(7,7),1.6)
        if z.max()-z.min()<6:continue
        _,mask=cv2.threshold(cv2.normalize(z,None,0,255,cv2.NORM_MINMAX,cv2.CV_8U),0,255,cv2.THRESH_OTSU)
        for m in (mask,255-mask):
            cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for c in cs:
                area=cv2.contourArea(c)
                if not .20*m.size<area<.89*m.size:continue
                q=cv2.approxPolyDP(c,.018*cv2.arcLength(c,True),True)
                if len(q)!=4 or not cv2.isContourConvex(q):continue
                pts=order_corners(q)/scale
                if np.min(pts)<5 or np.any(pts>[w-6,h-6]):continue
                candidates.append((area,pts))
    for _,pts in sorted(candidates,key=lambda c:-c[0]):
        lines=[]
        for a,b in zip(pts,np.roll(pts,-1,axis=0)):
            # İlk geçiş köşe yuvarlaması ve gölge kaynaklı büyük kaymaları giderir.
            x,ok=profiles(frame,a,b,w/320)
            if ok.sum()>=125:
                u,v,c,d=cv2.fitLine(x[ok].astype('f'),cv2.DIST_HUBER,0,.01,.01).ravel()
                n=np.array([-v,u])
                if abs((b-a)@n)<.12*np.linalg.norm(b-a):
                    a,b=(p-((p-[c,d])@n)*n for p in (a,b))
            x,ok=profiles(frame,a,b,w/640)
            if not supported(ok):break
            u,v,c,d=cv2.fitLine(x[ok].astype('f'),cv2.DIST_HUBER,0,.01,.01).ravel()
            n=np.array([-v,u])
            if np.percentile(abs((x[ok]-[c,d])@n),85)>3*w/640:break
            lines.append((n,n@[c,d]))
        if len(lines)==4:
            fitted=np.float32([np.linalg.solve(*zip(lines[i-1],lines[i])) for i in range(4)])
            if np.max(np.linalg.norm(fitted-pts,axis=1))<26*w/640:return fitted
    raise ValueError("A4 için mat ve kontrastlı zemin kullanın veya dört köşeyi elle seçin.")


def contrast(frame):
    """Görsel yardım. Ölçüm ve hizalama bu piksel değerlerini kullanmaz."""
    smooth=cv2.GaussianBlur(frame,(5,5),1.2).astype('f')
    # Düşük frekanslı aydınlatmayı çıkar. Kâğıdın hem renk hem ton farkını göster.
    small=cv2.resize(smooth,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
    base=cv2.resize(cv2.GaussianBlur(small,(0,0),4),frame.shape[1::-1],interpolation=cv2.INTER_LINEAR)
    d=smooth-base
    edge=np.sqrt(np.mean(d*d,axis=2))
    dark=255-cv2.cvtColor(smooth,cv2.COLOR_BGR2GRAY)
    low,high=np.percentile(dark[::4,::4],[2,98])
    val=24+87*np.clip((dark-low)/max(28,high-low),0,1)+np.clip((edge-.8)*23,0,140)
    return cv2.cvtColor(np.uint8(val),cv2.COLOR_GRAY2BGR)


def snap(frame,points):
    """Yalnız güvenilir dört kenar varsa hizalama öner. Elle seçimi bozma."""
    p=np.asarray(points,dtype='f')
    if p.shape!=(4,2) or not cv2.isContourConvex(p) or cv2.contourArea(p,oriented=True)<.16*frame.shape[0]*frame.shape[1]:
        raise ValueError("Köşeleri sol üstten saat yönünde seçin.")
    scale=frame.shape[1]/640
    lines=[]
    for side,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
        x,ok=profiles(frame,a,b,scale)
        if not supported(ok):
            raise ValueError(["Üst","Sağ","Alt","Sol"][side]+" kenar belirsiz. Seçim korundu.")
        u,v,c,d=cv2.fitLine(x[ok].astype('f'),cv2.DIST_HUBER,0,.01,.01).ravel()
        n=np.array([-v,u])
        if np.percentile(abs((x[ok]-[c,d])@n),85)>3*scale:
            raise ValueError("Kenar uyumu zayıf. Seçim korundu.")
        lines.append((n,n@[c,d]))
    q=np.float32([np.linalg.solve(*zip(lines[i-1],lines[i])) for i in range(4)])
    lens=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
    pair=(lens[:2]+lens[2:])/2
    if (not np.isfinite(q).all() or np.any(q<0) or np.any(q>np.array(frame.shape[1::-1])-1)
        or not cv2.isContourConvex(q) or np.max(np.linalg.norm(p-q,axis=1))>12*scale
        or min(pair)<1 or abs(max(pair)/min(pair)-297/210)>.09
        or np.max(abs(lens[:2]-lens[2:])/pair)>.11):
        raise ValueError("Hizalama güvenilir değil. Seçim korundu.")
    return q.tolist()
