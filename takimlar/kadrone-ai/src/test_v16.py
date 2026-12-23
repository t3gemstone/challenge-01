"""Giriş olayları, A4 köşe önerisi, çokgenler ve liste sayfaları."""
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from hdmi import render
from hdmi_kontrol import Controls
from istasyon import Station, StableMeasurements
from kamera_otomatik import camera_hint
from olc import annotate, measure, measurement_fields

def controls_test():
    station=Station(0)
    table=np.full((480,640,3),(190,201,212),np.uint8)
    paper=table.copy()
    paper[92:390,110:531]=203
    station.camera.average=lambda:paper.copy()
    station.update('auto',{})
    c=Controls()
    k=c.keyboard
    def send(seq):
        for event in k.terminal_keys(seq):c.click(station,*event)
    send(b'\r')
    assert c.boost and c.stage=="corners" and (k.x,k.y)==c.guide[0]
    send(b'\x1b[C')
    assert k.x==c.guide[0][0]+1
    send(b'\x1b[D\r')
    assert (k.x,k.y)==c.guide[1]
    send(b'\x7f')
    assert not c.points and (k.x,k.y)==c.guide[0]
    send(b'\r\r\r\r')
    assert c.aligned and len(c.points)==4
    send(b'6')
    assert not c.boost and np.array_equal(paper,c.photo)
    send(b'\r')
    assert c.stage=="empty"
    station.camera.average=lambda:table.copy()
    send(b'\r')
    assert c.stage=="live" and station.background is not None
    k.close()

def polygon_test():
    b=np.full((480,640,3),190,np.uint8)
    for n in (3,4,5,6,8):
        t=np.arange(n)*2*np.pi/n
        poly=np.int32(225+110*np.stack([np.cos(t),np.sin(t)],1))
        a=b.copy()
        cv2.fillPoly(a,[poly],(25,45,140))
        parts=measure(a,b,np.diag([.5,.5,1]))
        assert len(parts)==1 and len(parts[0]['edges_mm'])==n
        assert np.max(abs(np.array(parts[0]['edges_mm'])-110*np.sin(np.pi/n)))<2
        assert np.any(a!=annotate(a,parts,None))
    m=StableMeasurements()
    poly=np.int32([[60,70],[180,30],[310,150],[240,270],[90,180]])
    for j in range(9):
        vertices=np.roll(poly[::(-1 if j%2 else 1)],j,axis=0)
        if j==8:vertices=vertices[:-1]
        d=np.linalg.norm(vertices-np.roll(vertices,-1,axis=0),axis=1)
        item=dict(kind="polygon",center=(170,130),outline=vertices,span_mm=[250,240],edges_mm=d.tolist())
        parts,_,_=m.update([item],None)
        if j==0:first=item['edges_mm']
        if j<8:assert np.allclose(item['edges_mm'],first)
        else:assert len(item['edges_mm'])==4
    c=Controls()
    status=dict(parts=[measurement_fields(item),dict(kind='polygon',span_mm=[1,2],edges_mm=list(range(14)))],samples=7)
    for page in (0,1,2,3,0):
        assert render(a,status,c).shape==(720,1280,4)
        assert c.page==page and c.pages==3
        c.click(None,15,0,0)
    c.keyboard.close()

if __name__=='__main__':
    controls_test()
    polygon_test()
    with TemporaryDirectory() as root:
        fd=Path(root)/'424242/fd'
        fd.mkdir(parents=True)
        (fd/'6').symlink_to('/dev/video2')
        assert '424242' in camera_hint([2],Path(root))
    print("V16 OK")
