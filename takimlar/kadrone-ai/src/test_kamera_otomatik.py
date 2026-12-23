"""Kamera olmadan gerçek iş parçacıklarıyla kaynak değişimi testi."""
import tempfile
from pathlib import Path
import time

import numpy as np

from kamera_otomatik import AutoCamera, usb_devices


class Feed:
    def __init__(self,value,alive):
        self.value=value
        self.alive=alive
        self.closed=False

    def isOpened(self):
        return not self.closed

    def read(self):
        time.sleep(.01)
        if self.closed or not self.alive():
            return False,None
        return True,np.full((48,64,3),self.value,np.uint8)

    def release(self):
        self.closed=True


def wait(check):
    end=time.monotonic()+6
    while not check():
        if time.monotonic()>end:
            raise AssertionError("Kamera geçişi zaman aşımı")
        time.sleep(.02)


def test_devices():
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        for number,driver,index in [(0,"vdec",0),(1,"vdec",0),(3,"uvcvideo",1),(2,"uvcvideo",0)]:
            node=root/f"video{number}"
            (node/"device"/driver).mkdir(parents=True)
            (node/"device/driver").symlink_to(driver)
            (node/"index").write_text(str(index))
        assert usb_devices(root)==[2,3]


def test_switch():
    devices = [3]
    attempts = []

    def usb(number):
        attempts.append(number)
        return Feed(number, lambda: number in devices and number != 3)

    camera = AutoCamera(lambda: devices.copy(), usb)
    camera.start()
    try:
        wait(lambda: 3 in attempts)
        assert camera.connection == 0 and camera.source is None
        devices.append(2)
        wait(lambda: camera.source == 2)
        assert camera.connection == 1 and camera.latest().mean() == 2
        devices.clear()
        wait(lambda: camera.source is None)
        devices.append(5)
        wait(lambda: camera.source == 5)
        assert camera.connection == 2 and camera.latest().mean() == 5
    finally:
        camera.close()
    assert not camera.thread.is_alive()


def test_calibration_reset():
    from istasyon import Station
    devices=[2]
    camera=AutoCamera(lambda:devices.copy(),lambda n:Feed(55,lambda:n in devices))
    station=Station(camera)
    station.start()
    try:
        wait(lambda:station.previous_connection==1)
        with station.lock:
            station.matrix=np.eye(3)
            station.pending=station.background=station.reference=camera.latest()
            station.factor=1.02
        devices[:] = [5]
        wait(lambda:station.previous_connection==2)
        with station.lock:
            assert station.matrix is station.pending is station.background is station.reference is None
            assert station.factor==1 and station.auto is not None
            assert station.overlay is None
    finally:
        station.close()


if __name__=="__main__":
    test_devices()
    test_switch()
    test_calibration_reset()
    print("OK")
