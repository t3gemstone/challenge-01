"""A4 kenar eğriliği, düz görüntü ve belirsiz referans kontrolleri."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import cv2
import numpy as np
from auto_a4 import detect
from lens import calibrate
from olc import a4_transform, project, A4

def check():
    image=np.full((480,640,3),60,np.uint8)
    cv2.rectangle(image,(65,60),(574,420),(235,)*3,-1)
    matrix=a4_transform(detect(image))
    assert calibrate(image,matrix) is None
    assert calibrate(np.zeros_like(image),matrix) is None
    y,x=np.indices(image.shape[:2],dtype=np.float32)
    p=np.dstack((x-320,y-240))
    for k in (.028,-.025):
        grid=np.float32([320,240])+p*(1+k*(p*p).sum(2)[:,:,None]/320**2)
        distorted=cv2.remap(image,np.float32(grid),None,cv2.INTER_LINEAR)
        H=a4_transform(detect(distorted))
        lens=calibrate(distorted,H)
        assert lens and abs(lens.k-k)<.004, (k, lens and lens.k)
        corners=project(A4,np.linalg.inv(matrix))
        assert np.max(abs(project(corners,lens.matrix)-A4))<.6
        assert lens.correct(distorted).shape==image.shape
    print("A4 lens kontrolleri geçti")

if __name__=='__main__':
    check()
