"""HDMI için tak-çalıştır USB kamera."""
from pathlib import Path
import time
import os

import cv2

from capture_usb import Camera

WAIT = "USB kamerayı O1’e bağlayın."

def camera_hint(devices,root=Path("/proc")):
    if not devices:return WAIT
    targets={f"/dev/video{d}" for d in devices}
    for proc in root.glob("[0-9]*"):
        if proc.name==str(os.getpid()):continue
        try:
            for fd in (proc/"fd").iterdir():
                if os.readlink(fd) in targets:
                    return f"Kamera başka bir uygulamada açık (PID {proc.name}). O uygulamayı kapatın. Yeniden deniyorum."
        except OSError:continue
    return "USB kamera bulundu, görüntü alınamadı. Bağlantıyı kontrol edin. Yeniden deniyorum."


def usb_devices(root=Path("/sys/class/video4linux")):
    """Yalnız USB video sınıfını tara. O1'in VPU düğümlerini açma."""
    candidates=[]
    for node in root.glob("video*"):
        if not node.name[5:].isdigit():
            continue
        try:
            if (node/"device/driver").resolve(strict=True).name!="uvcvideo":
                continue
            index=int((node/"index").read_text())
            candidates.append((index,int(node.name[5:])))
        except (ValueError,OSError):
            continue
    return [number for _,number in sorted(candidates)]


def webcam(number):
    cap=cv2.VideoCapture(number,cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,2)
        return cap
    except Exception:
        cap.release()
        raise


def read(cap):
    ok,image=cap.read()
    if not ok or image is None or image.ndim!=3 or image.shape[2]!=3 or not image.size:
        raise RuntimeError("Geçerli renkli kare alınamadı")
    return image


class AutoCamera(Camera):
    def __init__(self, devices=usb_devices, open_usb=webcam):
        super().__init__("auto")
        self.devices = devices
        self.open_usb = open_usb
        self.source = None
        self.error = WAIT

    def _send(self, source, image):
        with self.lock:
            if self.source != source or self.frame is None or self.frame.shape != image.shape:
                self.connection += 1
                self.times.clear()
                self.source = source
                print(f"USB kamera /dev/video{source}", image.shape, flush=True)
            self.publish(image)

    def _clear(self):
        with self.lock:
            self.source = None
            self.frame = None
            self.times.clear()
            self.error = WAIT
            self.lock.notify_all()

    def run(self):
        retry = {}
        while not self.done.is_set():
            devices = self.devices()
            retry = {device: until for device, until in retry.items() if device in devices}
            attempted=False
            for number in devices:
                if self.done.is_set() or time.monotonic() < retry.get(number, 0):
                    continue
                attempted=True
                cap = None
                accepted = False
                try:
                    cap = self.open_usb(number)
                    if cap is None:
                        continue
                    for _ in range(4):
                        image = read(cap)
                    accepted = True
                    while not self.done.is_set():
                        self._send(number, image)
                        image = read(cap)
                except (cv2.error, RuntimeError, OSError) as exc:
                    if accepted:
                        print("USB kamera bağlantısı kesildi", exc, flush=True)
                finally:
                    if accepted:
                        self._clear()
                    if cap is not None:
                        cap.release()
                    retry[number] = time.monotonic() + 5
                if accepted:
                    break
            if not self.done.is_set() and (attempted or not devices):
                message=camera_hint(devices)
                with self.lock:self.error=message
            self.done.wait(.6)
