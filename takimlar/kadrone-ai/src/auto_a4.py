"""A4-first calibration for a fixed, near overhead camera and an empty table."""
import cv2
import numpy as np
from referans import find_a4,order_corners
from olc import grey,paper_corners,a4_transform


def strengths(frame,points,colors=False):
    g=cv2.GaussianBlur(frame if colors else grey(frame),(5,5),0)
    scores=[]
    for a,b in zip(points,np.roll(points,-1,axis=0)):
        v=b-a
        n=np.array([-v[1],v[0]])/np.linalg.norm(v)
        coords=a+np.linspace(.08,.92,120)[:,None,None]*v+np.arange(-5,6)[None,:,None]*n
        profiles=cv2.remap(g,*np.float32(coords).transpose(2,0,1),cv2.INTER_LINEAR)
        scores.append(np.linalg.norm(np.ptp(np.median(profiles.astype(float)-profiles[:,5:6],axis=0),axis=0)))
    return np.array(scores)


def detect(frame, *, seed_frame=None, color=False):
    h,w=frame.shape[:2]
    source=frame if seed_frame is None else seed_frame
    if color:
        from kagit import color_seed
        seed=pts=color_seed(frame)
    else:
        seed=order_corners(find_a4(source))
        seed*=np.float32([w/source.shape[1],h/source.shape[0]])
        pts=paper_corners(frame,seed)
    if (not np.isfinite(pts).all() or not cv2.isContourConvex(pts)
        or np.min(pts)<6 or np.any(pts>[w-7,h-7])
        or np.max(np.linalg.norm(pts-seed,axis=1))>14
        or not .20<cv2.contourArea(pts,oriented=True)/(w*h)<.89):
        raise ValueError("A4 dört kenarıyla görünmeli ve kadrajın en az beşte birini kaplamalı.")
    edges=np.roll(pts,-1,axis=0)-pts
    sides=np.linalg.norm(edges,axis=1)
    pair=(sides[:2]+sides[2:])/2
    directions=edges/sides[:,None]
    if (abs(max(pair)/min(pair)-297/210)>.065 or
        np.max(abs(sides[:2]-sides[2:])/pair)>.085 or
        np.max(abs((directions*np.roll(directions,1,axis=0)).sum(1)))>.105):
        raise ValueError("A4 oranı veya açı uygun değil. Kamerayı masaya dik tutun.")
    mask=np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(mask,np.int32(.94*pts+.06*pts.mean(0)),255)
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    if cv2.mean(hsv[:,:,1],mask)[0]>58 or cv2.mean(hsv[:,:,2],mask)[0]<105:
        raise ValueError("Beyaz A4 ve dengeli ışık kullanın.")
    scores=strengths(frame,pts)
    if not color and (min(scores)<2 or np.median(scores)<4):
        raise ValueError("A4 kenarları zayıf. Daha koyu, düz bir zemin kullanın.")
    return pts


def detect_live(frame):
    """JPEG blokları konturu bozarsa ilk köşeleri küçük görüntüde ara."""
    try:
        return detect(frame)
    except ValueError as original:
        small=cv2.resize(frame,None,fx=.75,fy=.75,interpolation=cv2.INTER_AREA)
        try:
            return detect(frame,seed_frame=small)
        except ValueError:
            try:
                return detect(frame,color=True)
            except (ValueError,cv2.error,np.linalg.LinAlgError):
                raise original from None


def bare_table(frame):
    g=grey(frame)
    # Reject remaining objects, hands and displaced sheets on the working area.
    g=cv2.resize(g,(640,480),interpolation=cv2.INTER_AREA)[8:-8,8:-8]
    edges=cv2.Canny(cv2.GaussianBlur(g,(5,5),0),24,55)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    height,width=edges.shape
    for contour in contours:
        if cv2.arcLength(contour,True)<=32:
            continue
        x,y,w,h=cv2.boundingRect(contour)
        # A thin line spanning opposite borders near the rim is the edge of the mat.
        horizontal_rim=(x==0 and w==width and (y+h<=.10*height or y>=.90*height))
        vertical_rim=(y==0 and h==height and (x+w<=.10*width or x>=.90*width))
        if horizontal_rim or vertical_rim:
            continue
        return False
    try:
        detect_live(frame)
        return False
    except (ValueError,cv2.error,np.linalg.LinAlgError):
        return True


class AutoA4:
    def __init__(self):
        self.points=None
        self.samples=[]
        self.total=None
        self.prev=None
        self.msg="Dört köşesi görünen boş A4 yerleştirin. Açık zeminde «Büyüteçle A4 seç» kullanabilirsiniz."
        self.last=-1
        self.count=0

    def reset_window(self):
        self.samples=[]
        self.total=None
        self.count=0

    def step(self,frame,now):
        if now-self.last<.12:
            return
        self.last=now
        small=cv2.resize(grey(frame),(320,240),interpolation=cv2.INTER_AREA)
        prev,self.prev=self.prev,small
        if self.points is not None and self.reference.shape!=frame.shape:
            self.__init__()
            return
        if prev is None or np.mean(cv2.absdiff(small,prev)>12)>.001:
            self.reset_window()
            self.msg="A4’ü kaldırın ve masayı boş bırakın." if self.points is not None else "A4’ü sabit bırakın. Elinizi kadrajdan çekin."
            return
        if self.points is None:
            try:
                pts=detect_live(frame)
            except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
                self.reset_window()
                self.msg=str(exc) if isinstance(exc,ValueError) else "A4 köşeleri doğrulanamadı."
                return
            if self.samples:
                base=self.samples[0]
                pts=min((np.roll(pts,k,axis=0) for k in range(4)),key=lambda x:np.linalg.norm(x-base))
                if np.max(np.linalg.norm(pts-base,axis=1))>max(2.5,frame.shape[1]*.0035):
                    self.reset_window()
            self.samples.append(pts)
            self.msg=f"A4 doğrulanıyor · {len(self.samples)}/7"
        else:
            if np.count_nonzero(strengths(frame,self.points,True)>=np.maximum(3,self.scores*.6))>=2 or not bare_table(frame):
                self.reset_window()
                self.msg="A4 algılandı. Kâğıdı kaldırın ve masayı boş bırakın."
                return
            self.msg=f"Boş masa doğrulanıyor · {self.count+1}/7"
        if self.total is None:
            self.total=frame.astype(np.float32)
        else:
            cv2.accumulate(frame,self.total)
        self.count+=1
        if self.count<7:
            return
        avg=cv2.convertScaleAbs(self.total,alpha=1/7)
        if self.points is None:
            points=np.float32(np.median(self.samples,axis=0))
            self.reset_window()
            matrix=a4_transform(points)
            if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix)!=3:
                self.msg="A4 konumunu değiştirin."
                return
            self.reference=avg
            self.points=points
            self.matrix=matrix
            self.scores=strengths(avg,points,True)
            self.msg="A4 algılandı. Kâğıdı kaldırın ve masayı boş bırakın."
            return
        self.reset_window()
        return avg,self.reference,self.matrix
