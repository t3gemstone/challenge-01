from pathlib import Path
import cv2
import numpy as np
from ai_maske import Segmenter
from olc import measure,circular_outline,project
from hassas import rescue_disk

def check():
    cv2.setNumThreads(2)
    ai=Segmenter(Path(__file__).resolve().parents[1]/'model/nesne-maske.onnx')
    H=np.diag([.56,.56,1])
    table=np.full((480,640,3),180,np.uint8)
    for k in range(12):
        f=table.copy()
        c=(205,220)
        shadow=np.full(table.shape[:2],255,np.uint8)
        cv2.circle(shadow,c,94,0,-1)
        cv2.circle(shadow,(219+k,238),92,0,-1)
        contour=cv2.findContours(255-shadow,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0]
        f[shadow==0]=112
        for r,v in [(94,15),(47,165),(6,25)]:
            cv2.circle(f,c,r,(v,)*3,-1,cv2.LINE_AA)
        cv2.rectangle(f,(451,180),(546,332),(20,25,155),-1)
        f=cv2.GaussianBlur(f,(5,5),1.1)
        assert circular_outline(contour,project(contour,H)) is None
        a=rescue_disk(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),contour,H,ai.edge)
        assert a and abs(a['outer_mm']-188*.56)<1
        items=measure(f,table,H,ai)
        assert [i['kind'] for i in items]==['round','rectangle'],items
        assert abs(items[0]['outer_mm']-188*.56)<1,items
        assert items[0].get('hole_mm',0)<12
    for n in (4,6,8):
        theta=np.arange(n)*2*np.pi/n
        poly=np.int32(200+100*np.stack([np.cos(theta),np.sin(theta)],1))
        g=np.full((480,640),180,np.uint8)
        cv2.fillPoly(g,[poly],10)
        assert not rescue_disk(g,poly,H,ai.edge)
        face=table.copy()
        cv2.fillPoly(face,[poly],(27,51,145))
        parts=measure(face,table,H,ai)
        assert len(parts)==1 and parts[0]["kind"]!="round",(n,parts)
    from istasyon import StableMeasurements
    stream=StableMeasurements()
    for k in range(12):
        part=dict(kind='round',center=(101,100),outer_mm=106.)
        if k%2:part['hole_mm']=7.
        _,_,count=stream.update([part],None)
        assert count==min(7,k+1)
    print('Intermittent opening continuity OK')
    print('12 wheel + card scenes and 3 polygon controls OK')
if __name__=='__main__':check()
