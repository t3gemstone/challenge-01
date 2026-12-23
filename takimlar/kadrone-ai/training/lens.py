"""A4 doğrularından tek katsayılı radyal bozulma kestirimi."""
import cv2
import numpy as np
from olc import A4, a4_transform, project


def estimate(reference, matrix):
    """Dört güvenilir kenar ortak bir eğrilik göstermiyorsa özgün dönüşümü koru."""
    h, w = reference.shape[:2]
    center = np.array([w/2, h/2])
    scale = w/2
    corners = project(A4, np.linalg.inv(matrix))
    gray = cv2.GaussianBlur(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), (5,5), 1)
    edges = []
    for a,b in zip(corners, np.roll(corners,-1,axis=0)):
        direction = (b-a)/max(np.linalg.norm(b-a),1.)
        normal = np.array([-direction[1], direction[0]])
        xy = a+(b-a)*np.linspace(.07,.93,180)[:,None]
        grid = xy[:,None,:]+normal*np.arange(-10,11)[None,:,None]
        profile = cv2.remap(gray, np.float32(grid), None, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE).astype(float)
        gradients = np.maximum(profile[:,2:]-profile[:,:-2],0)
        shift = (gradients@np.arange(-9,10))/np.maximum(gradients.sum(1),1)
        ok = (gradients.max(1)>10) & (abs(shift)<7)
        if ok.sum()<150:
            return None
        points = (xy+shift[:,None]*normal)[ok]-center
        edges.append((points, np.sum(points**2,axis=1)[:,None]/scale**2))

    def fit(k):
        lines, errors = [], []
        for points, radius2 in edges:
            corrected = points*(1+k*radius2)
            mean = corrected.mean(0)
            normal = np.linalg.svd(corrected-mean,full_matrices=False)[2][-1]
            lines.append((normal,normal@mean))
            errors.append(np.minimum(((corrected-mean)@normal)**2,4).mean())
        return lines, np.array(errors)

    base = fit(0)[1]
    if base.mean()<.08:
        return None
    def loss(k):
        return fit(k)[1].mean()
    coarse = min(np.arange(-.08,.081,.01),key=loss)
    k = min(np.linspace(coarse-.01,coarse+.01,21),key=loss)
    lines, error = fit(k)
    if (not .006<=abs(k)<=.08 or error.mean()>.4*base.mean()
            or error.mean()>.4 or np.count_nonzero(error<base*.75)<3
            or np.any(error>base+.08)):
        return None
    refined = []
    for i,(n,d) in enumerate(lines):
        other, offset = lines[i-1]
        if abs(n[0]*other[1]-n[1]*other[0])<.7:
            return None
        refined.append(center+np.linalg.solve([other,n],[offset,d]))
    refined = np.float32(refined)
    if not cv2.isContourConvex(refined) or np.max(np.linalg.norm(refined-corners,axis=1))>.06*w:
        return None
    return float(k), a4_transform(refined)


class Lens:
    def __init__(self, shape, k, matrix):
        self.matrix = matrix
        self.k = k
        h,w = shape[:2]
        center = np.float32([w/2,h/2])
        y,x = np.indices((h,w),dtype=np.float32)
        p = np.dstack([x,y])-center
        r = k*np.sum(p*p,axis=2)/(w/2)**2
        factor = np.ones_like(r)
        for _ in range(10):
            factor = 1/(1+r*factor**2)
        self.grid = cv2.convertMaps(center+p*factor[:,:,None],None,cv2.CV_16SC2)

    def correct(self, image):
        return cv2.remap(image,*self.grid,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

def calibrate(reference,matrix):
    try:
        result = estimate(reference,matrix)
        if result is not None:
            return Lens(reference.shape,*result)
    except (cv2.error, np.linalg.LinAlgError, ValueError):
        pass
    return None
