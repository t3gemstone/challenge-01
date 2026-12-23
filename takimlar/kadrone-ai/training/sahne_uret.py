"""Ölçüsü analitik olarak bilinen perspektifli 2B test görüntüleri üretir."""
from pathlib import Path
import argparse,json
import cv2
import numpy as np


def make(root,seed,count):
    r=np.random.default_rng(seed)
    cv2.setNumThreads(1)
    for folder in ('girdi','hedef','referans'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    def write(path,img):
        cv2.imencode('.png',np.clip(np.rint(img),0,255).astype('uint8'),[cv2.IMWRITE_PNG_COMPRESSION,5])[1].tofile(root/path)
    y,x=np.mgrid[0:480,0:640].astype('f')
    cases=['kart','halka','disk','ikili','uc','buyuk','soluk','bos','gobek','kucuk']
    for k in range(4):
        corners=np.float32([[50,51],[587,51],[587,429],[50,429]])+r.uniform(-8,8,(4,2)).astype('f')
        plane=np.float32([[0,0],[297,0],[297,210],[0,210]])
        H=cv2.getPerspectiveTransform(plane,corners)
        X,Y=cv2.perspectiveTransform(np.dstack((x,y)),np.linalg.inv(H)).transpose(2,0,1)
        bg=(137+8*k+.035*x-.023*y+5*np.sin(x/80+y/50))[:,:,None]+r.uniform(-5,5,3)
        def mix(dst,dist,col,off=0.):
            alpha=np.clip(.5-(dist-off)*1.8,0.,1.)[:,:,None]
            return dst+(np.asarray(col)-dst)*alpha
        paper=mix(bg,np.maximum(abs(X-148.5)-148.5,abs(Y-105)-105),228)
        write('referans/a4-%d.png'%k,cv2.GaussianBlur(paper,(7,7),1))
        write('referans/masa-%d.png'%k,bg)
        for i in range(k,count,4):
            name=f'{i:04d}'
            scene=cases[(i+i//10*3)%len(cases)]
            objects=[]
            frame=bg*r.uniform(.94,1.05)+r.uniform(-6,6,3)
            field=frame.copy()
            centers={'ikili':[(83,86),(195,134)],'uc':[(56,63),(141,138),(225,76)],'bos':[]}
            locations=centers.get(scene,[(148,105) if scene=='buyuk' else (r.uniform(70,227),r.uniform(63,147))])
            for j,(cx,cy) in enumerate(locations):
                angle=r.uniform(-1.5,1.5)
                dx,dy=X-cx,Y-cy
                u,v=dx*np.cos(angle)+dy*np.sin(angle),dy*np.cos(angle)-dx*np.sin(angle)
                rect=scene in ('kart','buyuk') or (scene in ('ikili','uc') and j==0) or (scene=='soluk' and i%2==0)
                hole=None
                if rect:
                    a,b=(r.uniform(130,161),r.uniform(67,86)) if scene=='buyuk' else (r.uniform(52,92),r.uniform(26,50))
                    rad=r.uniform(.4,4)
                    q1,q2=abs(u)-a/2+rad,abs(v)-b/2+rad
                    d=np.hypot(np.maximum(q1,0),np.maximum(q2,0))+np.minimum(np.maximum(q1,q2),0)-rad
                    dims=[a,b]
                else:
                    a=r.uniform(9,16) if scene=='kucuk' else r.uniform(22,79)
                    d=np.hypot(dx,dy)-a/2
                    dims=[a]
                    if scene in ('halka','gobek') or (scene=='uc' and j==1):
                        hole=a*(r.uniform(.14,.22) if scene=='gobek' else r.uniform(.27,.52))
                col=r.uniform(20,85,3) if r.random()<.74 or scene=='gobek' else r.uniform(201,248,3)
                if scene=='soluk':
                    col=bg[int(cy*1.8+51),int(cx*1.8+50)]+r.choice([-1,1])*r.uniform(23,38)
                shadow=cv2.GaussianBlur(np.roll(np.float32(d<0),(r.integers(1,6),r.integers(1,7)),axis=(0,1)),(19,19),3)
                frame=mix(frame-shadow[:,:,None]*r.uniform(6,32),d,col+np.sin(u/6)[:,:,None]*4)
                if rect and scene in ('kart','ikili'):
                    frame=mix(frame,np.maximum(abs(u+a*.17)-a*.08,abs(v)-b*.36),r.uniform(55,230,3))
                if scene=='gobek':
                    frame=mix(frame,np.hypot(dx,dy)-a*.30,217)
                if hole:
                    frame=mix(frame,np.hypot(dx,dy)-hole/2,field)
                xy=cv2.perspectiveTransform(np.float32([[[cx,cy]]]),H)[0,0].tolist()
                objects.append(dict(center=xy,kind='rectangle' if rect else 'round',dims=dims,hole=hole))
            img=cv2.GaussianBlur(frame,(7,7),r.uniform(.55,1.35))
            noise=cv2.resize(r.normal(0,1.5,(120,160)).astype('f'),(640,480),interpolation=cv2.INTER_CUBIC)
            write('girdi/'+name+'.png',img+noise[:,:,None])
            (root/'hedef'/(name+'.json')).write_text(json.dumps(dict(ref=k,group=scene,parts=objects),indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('--seed',type=int,default=3009)
    p.add_argument('--count',type=int,default=40)
    args=p.parse_args()
    make(args.directory,args.seed,args.count)
