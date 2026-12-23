"""Yerel HDMI paneli için USB klavye ve elle A4 seçimi."""
import os,sys,termios,tty
from kagit import snap,contrast
import ctypes
import fcntl
from pathlib import Path
import struct
import time

import cv2
import numpy as np

EVENT = struct.Struct("@llHHi")
LEFT, RIGHT = 272, 273
STEPS = ("Sol üst", "Sağ üst", "Sağ alt", "Sol alt")


def viewport(frame):
    h,w = frame.shape[:2]
    k = min(752/w,564/h)
    width,height = int(w*k),int(h*k)
    return 32+(752-width)//2,85+(564-height)//2,width,height


class Keyboard:
    def __init__(self):
        self.x,self.y = 566,42
        self.mouse=None
        self.mouse_retry=0
        self.tty=None
        self.escape=0
        self.picking=False
        if os.environ.get("GEMMETRIC_TERMINAL")=="1" and sys.stdin.isatty():
            self.tty=termios.tcgetattr(0)
            tty.setcbreak(0)
        self.arrows = None
        self.key_retry = 0

    def keys(self):
        # EVIOCSMASK yalnız yön, seçim ve F4–F9 olaylarını bu dosya tanıtıcısına iletir.
        directions={103:(0,-1),108:(0,1),105:(-1,0),106:(1,0)}
        if self.arrows is None and time.monotonic()>=self.key_retry:
            self.key_retry=time.monotonic()+2
            for path in sorted(Path("/dev/input/by-id").glob("usb-*-event-kbd"), key=lambda p: ("mouse" in p.name.lower(), "-if" in p.name)):
                fd=None
                try:
                    fd=os.open(path,os.O_RDONLY|os.O_NONBLOCK)
                    mask=(ctypes.c_ubyte*96)()
                    for key in [*directions,14,15,28,96,62,63,64,65,66,67]:
                        mask[key//8]|=1<<(key%8)
                    fcntl.ioctl(fd,0x40104593,struct.pack("@IIQ",1,96,ctypes.addressof(mask)))
                    self.arrows=fd
                    print("Yön tuşları hazır",flush=True)
                    break
                except OSError:
                    if fd is not None:
                        os.close(fd)
        if self.arrows is None:
            return
        try:
            data=os.read(self.arrows,EVENT.size*256)
            if not data:
                raise OSError()
        except BlockingIOError:
            return
        except OSError:
            os.close(self.arrows)
            self.arrows=None
            return
        for _,_,kind,code,value in EVENT.iter_unpack(data):
            if kind!=1 or not value:
                continue
            if self.picking and code in directions:
                if value==1:yield code,self.x,self.y
                continue
            if code in directions:
                dx,dy=directions[code]
                step=1 if value==1 else 9
                self.x=max(12,min(1264,self.x+dx*step))
                self.y=max(12,min(704,self.y+dy*step))
            elif value==1 and code in (14,15,28,96):
                yield (28 if code==96 else code),self.x,self.y
            elif value==1 and code in (62,63,64):
                yield code,self.x,self.y
            elif value==1 and code in (65,66):
                yield (66 if code==66 else RIGHT),self.x,self.y
            elif value==1 and code==67:
                yield LEFT,900,44

    def terminal_keys(self,data):
        for raw in data:
            if raw==27:
                self.escape=1
                continue
            if self.escape:
                if self.escape==1 and raw in (91,79):
                    self.escape=2
                    continue
                if raw<64:
                    self.escape=3
                    continue
                arrow=self.escape==2 and raw in b"ABCD"
                self.escape=0
                if not arrow:continue
                raw=b"wsda"[raw-65]
            if raw in (10,13,8,127,9):
                yield (28 if raw in (10,13) else 15 if raw==9 else 14),self.x,self.y
                continue
            ch=raw+32 if 65<=raw<=90 else raw
            speed=10 if raw!=ch else 1
            if ch==113:raise KeyboardInterrupt()
            if self.picking and ch in b"wasd":
                yield {119:103,97:105,115:108,100:106}[ch],self.x,self.y
                continue
            if ch in b"wasd":
                dx,dy={119:(0,-1),97:(-1,0),115:(0,1),100:(1,0)}[ch]
                self.x=max(0,min(1279,self.x+dx*speed))
                self.y=max(0,min(719,self.y+dy*speed))
            if 52<=ch<=57:yield ch+10,self.x,self.y

    def poll(self):
        yield from self.keys()
        if self.tty is not None:
            import select
            if select.select([0],[],[],0)[0]:
                data=os.read(0,64)
                if not data:raise KeyboardInterrupt()
                # Yerel konsoldaki Enter ve ok tuşlarını evdev zaten işliyor.
                if os.ttyname(0).startswith("/dev/pts/") or self.arrows is None:
                    yield from self.terminal_keys(data)
        if self.mouse is None and time.monotonic()>=self.mouse_retry:
            self.mouse_retry=time.monotonic()+2
            for path in Path("/dev/input/by-id").glob("usb-*-event-mouse"):
                try:
                    self.mouse=os.open(path,os.O_RDONLY|os.O_NONBLOCK)
                    break
                except OSError:pass
        if self.mouse is None:return
        try:
            data=os.read(self.mouse,EVENT.size*256)
            if not data:raise OSError()
        except BlockingIOError:return
        except OSError:
            os.close(self.mouse)
            self.mouse=None
            return
        for _,_,kind,code,value in EVENT.iter_unpack(data):
            if kind==2 and code==0:self.x=max(0,min(1279,self.x+value))
            if kind==2 and code==1:self.y=max(0,min(719,self.y+value))
            if kind==1 and code in (LEFT,RIGHT) and value==1:yield code,self.x,self.y

    def close(self):
        if self.tty is not None:
            try:termios.tcsetattr(0,termios.TCSADRAIN,self.tty)
            except OSError:pass
            self.tty=None
        if self.mouse is not None:
            os.close(self.mouse)
            self.mouse=None
        if self.arrows is not None:
            os.close(self.arrows)
            self.arrows = None




class Controls:
    def __init__(self):
        self.keyboard=Keyboard()
        self.reset()

    def reset(self):
        self.stage="live"
        self.photo=self.enhanced=self.aligned=None
        self.points=[]
        self.error=""
        self.connection=None
        self.boost=False
        self.guide=[]
        self.page=0
        self.pages=0

    def guide_corners(self):
        from auto_a4 import detect_live
        l,t,w,h=viewport(self.photo)
        H,W=self.photo.shape[:2]
        try:
            pts=detect_live(self.photo)
            return [(round(l+(float(x)+.5)*w/W-.5),round(t+(float(y)+.5)*h/H-.5)) for x,y in pts]
        except (ValueError,cv2.error,np.linalg.LinAlgError):
            # Sadece imleç başlangıçları. Onaylanmamış noktalar ölçeğe girmez.
            return [(l+round(w*x),t+round(h*y)) for x,y in ((.13,.15),(.87,.15),(.87,.85),(.13,.85))]

    def buttons(self):
        buttons=[(829,19,989,65,"F9  Otomatik","auto")]
        if self.stage!="empty":
            buttons.append((1003,19,1248,65,"F6  Normal görünüm" if self.boost else "F6  Kenarları göster","boost"))
        if self.stage=="live":
            buttons.append((614,19,815,65,"F5  Elle A4 seç","manual"))
        elif self.stage=="corners":
            buttons.append((614,19,815,65,"F7  Sonu geri al","undo"))
            if len(self.points)==4:
                buttons.extend([(826,478,1226,531,"F4  Elle seçime dön" if self.aligned else "F4  Otomatik hizala","align"),
                                (826,552,1226,615,"F8  Köşeleri onayla","accept")])
        else:buttons.append((826,552,1226,615,"F8  Boş masayı kaydet","empty"))
        return buttons

    def click(self,station,button,x,y):
        action=next((op for l,t,r,b,_,op in self.buttons() if l<=x<=r and t<=y<=b),None)
        enter=button==28
        if button==15:
            if self.stage=="live":self.page=(self.page+1)%(self.pages+1)
            return
        if enter:
            if self.stage=="live":
                state=station.status()
                if not state.get("auto") or state.get("auto_empty"):return
                button=63
            else:button=66
        if button in (RIGHT,65,14):action="undo"
        elif button==67:action="auto"
        elif button==66:
            if self.stage=="corners":action=None
            if self.stage=="empty":action="empty"
            elif self.stage=="corners" and len(self.points)==4:action="accept"
        elif button in (62,63,64):
            action={62:"align",63:"manual",64:"boost"}[button]
            if action not in [b[-1] for b in self.buttons()]:return
        self.error=""
        try:
            if action=="auto":
                station.update("auto",{})
                self.reset()
            elif action in ("manual","boost"):
                if self.stage=="live":
                    station.update("referans",{})
                    self.photo=station.pending
                    if self.photo is None:raise RuntimeError("Kamera bağlantısını kontrol edin.")
                    self.connection=station.camera.connection
                    self.stage="corners"
                    self.points=[]
                    self.guide=self.guide_corners()
                    self.keyboard.x,self.keyboard.y=self.guide[0]
                    self.page=0
                if action=="boost" or action=="manual":
                    if self.enhanced is None:self.enhanced=contrast(self.photo)
                    self.boost=not self.boost
            elif action=="empty":
                station.update("boş",{})
                self.reset()
            elif action=="align":
                self.aligned=None if self.aligned else snap(self.photo,self.camera_points())
            elif action=="accept":
                station.update("kağıt",{"points":self.aligned or self.camera_points()})
                self.stage="empty"
                self.photo=self.enhanced=None
                self.boost=False
            elif self.stage=="corners":
                if action=="undo":
                    self.aligned=None
                    if self.points:self.keyboard.x,self.keyboard.y=self.points.pop()
                elif len(self.points)<4:
                    l,t,w,h=viewport(self.photo)
                    if l<=x<l+w and t<=y<t+h:
                        if any(np.hypot(x-a,y-b)<10 for a,b in self.points):
                            raise ValueError("Bu köşeyi zaten seçtiniz.")
                        self.points.append([x,y])
                        if button==66 and len(self.points)<4:
                            self.keyboard.x,self.keyboard.y=self.guide[len(self.points)]
                        elif enter and len(self.points)==4:
                            self.aligned=snap(self.photo,self.camera_points())
        except (ValueError,RuntimeError,cv2.error,np.linalg.LinAlgError) as exc:
            self.error=str(exc) if isinstance(exc,(ValueError,RuntimeError)) else "Kenarlar doğrulanamadı. Tekrar deneyin."

    def camera_points(self):
        l,t,w,h=viewport(self.photo)
        H,W=self.photo.shape[:2]
        return [[min(W-1,max(0,(x-l+.5)*W/w-.5)),min(H-1,max(0,(y-t+.5)*H/h-.5))]
                for x,y in self.points]

    def update(self,station):
        if self.connection is not None and station.camera.connection!=self.connection:
            self.reset()
            station.update("auto",{})
        for event in self.keyboard.poll():
            self.click(station,*event)

    def visible(self):
        return self.keyboard.arrows is not None or self.keyboard.mouse is not None or self.keyboard.tty is not None

    @staticmethod
    def cursor(img,x,y):
        for width,col in ((4,(16,20,20,255)),(2,(110,255,225,255))):
            cv2.circle(img,(x,y),10,col,width,cv2.LINE_AA)
            cv2.drawMarker(img,(x,y),col,cv2.MARKER_CROSS,29,width,cv2.LINE_AA)
