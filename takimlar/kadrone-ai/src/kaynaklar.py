"""O1 kamera seçimi. Otomatik mod yalnızca yerel görüntü aygıtlarına bakar."""
import argparse
import json
import os
from pathlib import Path
import re
import select
import struct
import subprocess
import sys
import time
from urllib.parse import urlsplit

import cv2
import numpy as np
from kamera_otomatik import AutoCamera, camera_hint, usb_devices

FORMATS={"YUYV","UYVY","MJPG","JPEG","NV12","NV21","RGB3","BGR3","GREY","YU12","YV12"}
HEADER=struct.Struct("!II")

def parse_formats(output):
    return sorted(FORMATS.intersection(re.findall(r"\[\s*\d+\]:\s*'(.{4})'",output)))

def preferred_size(output):
    sizes={(int(w),int(h)) for w,h in re.findall(r"Size: Discrete (\d+)x(\d+)",output)}
    usable=[(w,h) for w,h in sizes if w<=1280 and h<=960]
    return max(usable,key=lambda wh:wh[0]*wh[1],default=None)


def discover(root=Path("/sys/class/video4linux")):
    usb=usb_devices(root)
    found=[]
    for node in root.glob("video*"):
        if not node.name[5:].isdigit():continue
        num=int(node.name[5:])
        try:
            name=(node/"name").read_text().strip()
            if any(x in name.lower() for x in ("wave5","encoder","decoder","vpu","metadata")):continue
            try:
                r=subprocess.run(["v4l2-ctl","-d","/dev/"+node.name,"--list-formats-ext"],
                                 capture_output=True,text=True,timeout=2,env=dict(os.environ,LC_ALL="C"))
                size=preferred_size(r.stdout)
                formats=parse_formats(r.stdout)
                if not formats:continue
            except FileNotFoundError:
                if num not in usb or (node/"index").read_text().strip()!="0":continue
                formats=[]
                size=None
            kind="USB" if num in usb else "V4L2"
            found.append(dict(kind=kind,device=num,name=f"{kind} · {node.name} · {name[:32]}",formats=formats,size=size))
        except (OSError,subprocess.TimeoutExpired):continue
    return sorted(found,key=lambda d:(d["kind"]!="USB",d["device"]))

def choices(devices):
    return devices+[
        dict(d,kind="gst",name="GStreamer · video"+str(d["device"])) for d in devices]

def arguments(argv=None):
    parser=argparse.ArgumentParser(description="GemMetric O1 · Kaynak seçimi")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--sec",action="store_true",help="HDMI seçim ekranını aç")
    group.add_argument("--liste",action="store_true",help="Yerel kameraları listele")
    group.add_argument("--kamera",type=int,metavar="N",help="/dev/videoN")
    group.add_argument("--gst",type=int,metavar="N",help="GStreamer ile /dev/videoN")
    group.add_argument("--akis",metavar="URL",help="RTSP veya HTTP(S) MJPEG adresi")
    group.add_argument("--video",metavar="DOSYA",help="Yerel deneme kaydı")
    opts=parser.parse_args(argv)
    if opts.akis is not None:
        u=urlsplit(opts.akis)
        if u.scheme not in ("rtsp","http","https") or not u.hostname or u.username is not None:
            parser.error("Kullanıcı bilgisi içermeyen RTSP veya HTTP(S) adresi girin.")
        return dict(kind="stream",name="Yerel ağ · "+u.scheme.upper(),path=opts.akis)
    if opts.video is not None:
        file=Path(opts.video).resolve()
        if not file.is_file() or file.suffix.lower() not in (".mp4",".avi",".mkv",".mov",".mjpeg"):
            parser.error("Yerel MP4, AVI, MKV, MOV veya MJPEG dosyası seçin.")
        return dict(kind="file",name="TEST · Video kaydı",path=str(file))
    devices=discover()
    if opts.liste:
        for d in devices:print(d["name"],", ".join(d["formats"]))
        if not devices:print("Uyumlu yerel kamera yok. USB bağlantısını veya CSI sürücüsünü kontrol edin.")
        parser.exit()
    number=opts.kamera if opts.kamera is not None else opts.gst
    if number is not None:
        for d in devices:
            if d["device"]==number:
                return d if opts.gst is None else dict(d,kind="gst",name=f"GStreamer · video{number}")
        parser.error("Kamera bulunamadı. --liste ile kullanılabilir kaynaklara bakın.")
    return choices(devices)

def gst_pipeline(d):
    fmt=d["formats"]
    supported={"YUYV":"YUY2","UYVY":"UYVY","NV12":"NV12","NV21":"NV21",
               "RGB3":"RGB","BGR3":"BGR","GREY":"GRAY8","YU12":"I420","YV12":"YV12"}
    raw=next((v for k,v in supported.items() if k in fmt),None)
    caps="video/x-raw,format="+raw if raw else "image/jpeg ! jpegdec" if {"JPEG","MJPG"}&set(fmt) else "video/x-raw"
    return (f'v4l2src device=/dev/video{int(d["device"])} ! {caps} ! queue leaky=downstream max-size-buffers=1 ! '
            'videoconvert ! video/x-raw,format=BGR ! appsink max-buffers=1 drop=true sync=false')

def open_capture(d):
    kind=d["kind"]
    if kind in ("file","stream"):return cv2.VideoCapture(d["path"],cv2.CAP_FFMPEG)
    if kind=="gst":return cv2.VideoCapture(gst_pipeline(d),cv2.CAP_GSTREAMER)
    cap=cv2.VideoCapture(d["device"],cv2.CAP_V4L2)
    if cap.isOpened():
        if d.get("size"):
            w,h=d["size"]
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,2)
    return cap

def normalize(a):
    if a.ndim==2:a=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR)
    if a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8:raise ValueError("BGR")
    h,w=a.shape[:2]
    scale=min(1,1280/w,960/h)
    if scale<1:a=cv2.resize(a,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(a)

def worker():
    # Olası sürücü/eklenti çökmesi HDMI ve TIDL sürecini kapatmasın.
    import resource
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    out=os.fdopen(os.dup(1),"wb")
    os.dup2(2,1)
    d=json.loads(sys.stdin.readline())
    cv2.setNumThreads(1)
    cap=open_capture(d)
    if not cap.isOpened():return 2
    try:
        fps=cap.get(cv2.CAP_PROP_FPS) if d["kind"]=="file" else 0
        delay=1/(fps if 1<=fps<=120 else 25)
        clock=time.monotonic()
        while True:
            ok,a=cap.read()
            if not ok or a is None:return 0 if d["kind"]=="file" else 3
            a=normalize(a)
            out.write(HEADER.pack(*a.shape[:2]))
            out.write(memoryview(a).cast("B"))
            out.flush()
            if d["kind"]=="file":
                clock+=delay
                time.sleep(max(0,clock-time.monotonic()))
    finally:cap.release()

def packet(pipe,size,stop,seconds):
    data=bytearray(size)
    view=memoryview(data)
    end=time.monotonic()+seconds
    while view:
        if stop.is_set() or time.monotonic()>end:raise TimeoutError()
        if not select.select([pipe],[],[],.15)[0]:continue
        n=os.readv(pipe.fileno(),[view])
        if not n:raise EOFError()
        view=view[n:]
    return data

class MultiCamera(AutoCamera):
    def __init__(self,config):
        super().__init__()
        self.config=config
        self.name=config["name"]
        self.error="Kamera aranıyor…"

    def receive(self,d):
        count=0
        identity={}
        if d["kind"] in ("file","stream") and os.geteuid()==0 and os.getenv("SUDO_UID") and os.getenv("SUDO_GID"):
            identity=dict(user=int(os.environ["SUDO_UID"]),group=int(os.environ["SUDO_GID"]),extra_groups=[])
        proc=subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"--worker"],
              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0,**identity)
        try:
            proc.stdin.write((json.dumps(d)+"\n").encode())
            proc.stdin.close()
            while not self.done.is_set():
                h,w=HEADER.unpack(packet(proc.stdout,8,self.done,8 if not count else 3))
                if not (1<=h<=960 and 1<=w<=1280):raise ValueError("Geçersiz boyut")
                frame=np.frombuffer(packet(proc.stdout,w*h*3,self.done,3),np.uint8).reshape(h,w,3)
                count+=1
                if count<4:continue
                with self.lock:
                    if self.frame is None or frame.shape!=self.frame.shape:
                        self.connection+=1
                        self.times.clear()
                        self.source=d.get("device",d["kind"])
                        self.name=d["name"]
                        print("Kaynak",self.name,w,h,flush=True)
                    self.publish(frame)
        except (EOFError,OSError,ValueError):
            pass
        finally:
            if not proc.stdin.closed:proc.stdin.close()
            proc.stdout.close()
            if proc.poll() is None:proc.terminate()
            try:proc.wait(timeout=.7)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=.7)
        return count>=4

    def run(self):
        auto=self.config["kind"]=="auto"
        while not self.done.is_set():
            devices=discover() if auto else [self.config]
            message="Kamera bulunamadı. USB bağlantısını veya CSI yapılandırmasını kontrol edin."
            for d in devices:
                if self.done.is_set():return
                try:received=self.receive(d)
                except (OSError,subprocess.SubprocessError):received=False
                if self.done.is_set():return
                if d["kind"]=="file":
                    message="Test kaydı bitti. Yeniden başlatın." if received else "Video okunamadı. Biçimi kontrol edin."
                elif d["kind"]=="stream":message="Akış kesildi. Adres, ağ ve kodeği kontrol edin. Yeniden deniyorum."
                elif d["kind"]=="gst":message="GStreamer görüntü alamadı. V4L2 modunu deneyin."
                else:message=camera_hint([d["device"]]).replace("USB kamera","Kamera")
                if received:break
            with self.lock:
                self._clear()
                self.error=message
            if self.config["kind"]=="file":return
            self.done.wait(2)

if __name__=="__main__":
    if sys.argv[1:]==["--worker"]:sys.exit(worker())
    arguments()
