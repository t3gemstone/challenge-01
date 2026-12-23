"""Klavye ile imleç kontrolü ve manuel kalibrasyon için ekransız regresyon testi."""
from hdmi import render
from hdmi_kontrol import Controls, Keyboard, EVENT, LEFT, RIGHT, viewport
import os
from istasyon import Station
from auto_a4 import detect
import numpy as np
import cv2


def scenes(width):
    blank=np.full((480,640,3),100,np.uint8)
    a4=blank.copy()
    cv2.rectangle(a4,(110,92),(530,389),(240,240,240),-1)
    part=blank.copy()
    cv2.circle(part,(320,240),42,(45,45,45),-1)
    return tuple(cv2.resize(image,(width,width*3//4)) for image in (blank,part,a4))


def test_manual():
    station=Station(0)
    for width,height in [(640,480),(960,720),(1280,720)]:
        _,_,a4=scenes(width)
        if height!=a4.shape[0]:
            a4=a4[:height]
            l,t,w,h=viewport(a4)
            assert t>85 and w==752
            continue
        station.camera.average=lambda: a4.copy()
        station.update('auto',{})
        controls=Controls()
        controls.click(station,LEFT,710,45)
        assert controls.stage=='corners'
        l,t,w,h=viewport(a4)
        corners=detect(a4)
        for x,y in corners:
            controls.click(station,LEFT,round(l+x*w/width),round(t+y*h/height))
        controls.click(station,RIGHT,0,0)
        assert len(controls.points)==3
        controls.click(station,LEFT,round(l+x*w/width),round(t+y*h/height))
        assert np.abs(corners-controls.camera_points()).max()<1.5
        render(a4,station.status(),controls)
        controls.click(station,LEFT,1000,580)
        assert controls.stage=='empty',controls.error
        station.camera.average=lambda: np.full_like(a4,125)
        controls.click(station,LEFT,1000,580)
        assert controls.stage=='live' and station.status()['empty']
        controls.click(station,LEFT,900,45)
        assert station.auto is not None

def test_input():
    keyboard=Keyboard()
    keyboard.x,keyboard.y=402,337
    keyboard.arrows,keys=os.pipe2(os.O_NONBLOCK)
    def event(code,value):
        return EVENT.pack(0,0,1,code,value)
    try:
        os.write(keys,event(106,1)+event(66,1)+event(65,1)+event(67,1))
        assert list(keyboard.poll())==[(66,403,337),(RIGHT,403,337),(LEFT,900,44)]
    finally:
        keyboard.close()
        os.close(keys)


if __name__=='__main__':
    test_input()
    test_manual()
