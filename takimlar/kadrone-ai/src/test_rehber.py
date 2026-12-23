"""Kontrast, hizalama, fare ve elle onay akışının donanımsız denemesi."""
from test_hdmi import *
from kagit import snap
from auto_a4 import detect_live

def check():
    blank=np.full((480,640,3),(190,201,212),np.uint8)
    a=blank.copy()
    a[92:390,110:531]=203
    corners=np.float32([[110,92],[530,92],[530,389],[110,389]])
    assert np.max(abs(detect_live(a)-corners))<3
    try:snap(blank,corners)
    except ValueError:pass
    else:raise AssertionError("Düz zeminde hizalama kabul edildi.")
    station=Station(0)
    station.camera.average=lambda:a.copy()
    station.update('auto',{})
    c=Controls()
    c.click(station,64,0,0)
    assert c.boost and np.array_equal(a,c.photo) and not np.array_equal(c.enhanced,a)
    c.keyboard.mouse,writer=os.pipe()
    os.set_blocking(c.keyboard.mouse,False)
    try:
        os.write(writer,EVENT.pack(0,0,2,0,7)+EVENT.pack(0,0,1,LEFT,1))
        c.update(station)
        assert c.points==[[c.guide[0][0]+7,c.guide[0][1]]],c.points
        c.click(station,65,0,0)
        l,t,w,h=viewport(a)
        for x,y in corners+[3,-3]:
            c.keyboard.x,c.keyboard.y=round(l+x*w/640),round(t+y*h/480)
            c.click(station,66,c.keyboard.x,c.keyboard.y)
        c.click(station,62,0,0)
        assert c.aligned and np.max(abs(corners-c.aligned))<1.6,c.error
        c.click(station,62,0,0)
        assert c.aligned is None
        c.click(station,62,0,0)
        c.click(station,66,0,0)
        assert c.stage=="empty" and np.array_equal(station.reference,a),c.error
        station.camera.average=lambda:blank.copy()
        c.click(station,66,0,0)
        assert c.stage=="live" and station.background is not None,c.error
        c.click(station,67,0,0)
        assert station.auto is not None
    finally:
        c.keyboard.close()
        os.close(writer)
if __name__=='__main__':check()
