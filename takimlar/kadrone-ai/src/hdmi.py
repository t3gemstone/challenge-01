"""Gemstone Minimal • yerel HDMI ekranı. Ağ üzerinden panel sunmaz."""
import ctypes as c
import fcntl
import mmap
from pathlib import Path
import os
import signal
import struct
import textwrap
import time

import cv2
import numpy as np
from hdmi_kontrol import Controls, viewport

ROOT = Path(__file__).resolve().parents[1]
STATUS = Path("/sys/class/drm/card0-HDMI-A-1/status")
FONT = c.CDLL("libcairo.so.2")


def cairo(name, result, *args):
    func = getattr(FONT, "cairo_" + name)
    func.argtypes, func.restype = args, result
    return func


P, I, D, S = c.c_void_p, c.c_int, c.c_double, c.c_char_p
surface = cairo("image_surface_create_for_data", P, P, I, I, I, I)
context = cairo("create", P, P)
select = cairo("select_font_face", None, P, S, I, I)
size = cairo("set_font_size", None, P, D)
color = cairo("set_source_rgb", None, P, D, D, D)
move = cairo("move_to", None, P, D, D)
show = cairo("show_text", None, P, S)
destroy = cairo("destroy", None, P)
release = cairo("surface_destroy", None, P)
flush = cairo("surface_flush", None, P)


class Screen:
    def __init__(self):
        with open("/dev/fb0", "r+b", buffering=0) as fb:
            v = struct.unpack_from("20I", fcntl.ioctl(fb, 0x4600, bytes(160)))
            w,h = v[:2]
            if v[4:7] != (0,0,32) or v[8:17] != (16,8,0,8,8,0,0,8,0):
                raise RuntimeError("XRGB8888 ekran biçimi gerekli")
            stride = int(Path("/sys/class/graphics/fb0/stride").read_text())
            self.mem = mmap.mmap(fb.fileno(), stride*h)
            self.pixels = np.ndarray((h,w,4), np.uint8, self.mem, strides=(stride,4,1))
        scale = min(w/1280, h/720)
        self.wh = int(1280*scale), int(720*scale)
        x,y = (w-self.wh[0])//2,(h-self.wh[1])//2
        self.pixels[:] = 0
        self.view = self.pixels[y:y+self.wh[1],x:x+self.wh[0]]
        print("HDMI",w,h,flush=True)

    def draw(self, image):
        self.view[:] = cv2.resize(image,self.wh,interpolation=cv2.INTER_NEAREST)

    def preview(self,frame,controls,redraw):
        # Kamera bölgesini tek geçişte ekran boyutuna taşı.
        x,y,w,h=viewport(frame)
        sx,sy=self.wh[0]/1280,self.wh[1]/720
        l,t,r,b=round(x*sx),round(y*sy),round((x+w)*sx),round((y+h)*sy)
        shape=(b-t,r-l,4)
        if not hasattr(self,"video") or self.video.shape!=shape:
            self.video=np.empty(shape,np.uint8)
            self.buffer=np.empty((*frame.shape[:2],4),np.uint8)
        if self.buffer.shape[:2]!=frame.shape[:2]:
            self.buffer=np.empty((*frame.shape[:2],4),np.uint8)
        cv2.cvtColor(frame,cv2.COLOR_BGR2BGRA,dst=self.buffer)
        cv2.resize(self.buffer,(r-l,b-t),dst=self.video,interpolation=cv2.INTER_NEAREST)
        if redraw is not None:
            self.background=cv2.resize(redraw,self.wh,interpolation=cv2.INTER_NEAREST)
            self.background[t:b,l:r]=self.video
            self.view[:]=self.background
        else:
            if self.previous is not None:
                region=self.previous
                self.view[region]=self.background[region]
            self.view[t:b,l:r]=self.video
        self.previous=None
        if controls.visible():
            # İmleç hareketi için yalnızca işaretçinin kapladığı alanı güncelle.
            x,y=round(controls.keyboard.x*sx),round(controls.keyboard.y*sy)
            left,top=max(0,x-17),max(0,y-17)
            region=np.s_[top:y+32,left:x+27]
            patch=self.background[region].copy()
            x0,y0=max(l,left),max(t,top)
            x1,y1=min(r,x+27),min(b,y+32)
            if x0<x1 and y0<y1:
                patch[y0-top:y1-top,x0-left:x1-left]=self.video[y0-t:y1-t,x0-l:x1-l]
            controls.cursor(patch,x-left,y-top)
            self.view[region]=patch
            self.previous=region

    def close(self):
        self.pixels[:] = 0
        del self.view,self.pixels
        self.mem.close()


def render(frame, s, controls=None, video=True):
    img = np.empty((720,1280,4),np.uint8)
    cv2.rectangle(img,(0,0),(1279,719),(26,19,12,255),-1)
    cv2.rectangle(img,(32,85),(783,648),(13,9,5,255),-1)
    cv2.rectangle(img,(804,85),(1247,648),(44,33,21,255),-1)
    if controls and controls.boost and controls.enhanced is not None:frame=controls.enhanced
    if video and frame is not None:
        x,y,w,h = viewport(frame)
        resized = cv2.resize(frame,(w,h))
        cv2.cvtColor(resized,cv2.COLOR_BGR2BGRA,dst=img[y:y+h,x:x+w])
    surf = surface(img.ctypes.data,1,1280,720,img.strides[0])
    cr = context(surf)
    mint,white,dim = (.28,.92,.76),(.94,.97,1),(.65,.74,.83)

    def label(x,y,t,n=20,rgb=white,bold=False):
        select(cr,b"DejaVu Sans",0,int(bold))
        size(cr,n)
        color(cr,*rgb)
        move(cr,x,y)
        show(cr,str(t).encode())

    try:
        from hdmi_kontrol import STEPS
        blue=(.49,.78,1)
        amber=(1,.78,.4)
        stage=controls.stage if controls else "live"
        hint=s.get("auto")
        err=s.get("camera_error") or s.get("error")
        step=1 if stage=="corners" else 2 if stage=="empty" or s.get("auto_empty") else 1 if hint or frame is None else 3
        parts=s.get("parts",[])
        stable=s.get("samples",0)>=7 and not any(s.get(k) for k in ("held","moving","checking","settling"))
        pages=[]
        if stable and step==3 and not err:
            for index,part in enumerate(parts,1):
                edges=part.get("edges_mm",[])
                for off in range(0,len(edges),12):
                    pages.append((index,off,edges))
        page=0
        if controls:
            controls.pages=len(pages)
            if controls.page>len(pages):controls.page=0
            page=controls.page
        def block(x,y,t,n=19,rgb=dim,limit=4):
            for i,line in enumerate(textwrap.wrap(str(t),int(638/n))[:limit]):
                label(x,y+int(n*1.42)*i,line,n,rgb)
        def rect(x,y,r,b,col):
            cv2.rectangle(img,(x,y),(r,b),(*col,255),-1)
        rect(32,20,76,64,(191,222,49))
        label(42,52,"G",29,(.02,.14,.2),True)
        label(89,53,"GemMetric",30,white,True)
        label(301,50,str(s.get("source","KADRONE_AI    /    O1"))[:25],16,dim,True)
        if "sources" in s:
            items=s["sources"]
            pos=s["index"]
            base=pos//6*6
            label(60,141,"Kamera seçimi",30,white,True)
            if items:
                label(615,140,f"{pos+1} / {len(items)}",18,mint)
            else:
                label(60,244,"Kamera bekleniyor",28,mint,True)
                label(60,293,"Kamerayı O1’e bağlayın. Liste kendiliğinden yenilenir.",21,white)
                label(60,344,"Kamera göründüğünde seçip Enter’a basın.",19,dim)
            for i,row in enumerate(items[base:base+6]):
                y=168+77*i
                picked=i+base==pos
                rect(54,y,760,y+62,(92,78,32) if picked else (44,33,21))
                label(74,y+39,row["name"][:51],19,mint if picked else white,picked)
            label(828,143,"Görüntü kaynağı",25,white,True)
            block(828,202,"Oklarla bir kaynak seçip Enter’a basın. Fareyle de seçebilirsiniz.",20)
            block(828,330,"Önce USB veya V4L2 satırını seçin. Aynı kameranın GStreamer satırı alternatif bağlantıdır.",18,blue,5)
            block(828,500,"Seçimden sonra A4 kalibrasyonu başlar. F9 listeyi yeniler.",18)
            label(38,697,"Kaynağı değiştirince A4 kalibrasyonu yeniden yapılır.",18,dim)
            if controls and controls.visible():controls.cursor(img,controls.keyboard.x,controls.keyboard.y)
            flush(surf)
            return img
        for i,(x,name) in enumerate([(825,"A4"),(928,"Boş masa"),(1088,"Ölçüm")],1):
            rect(x,107,x+(85 if i==1 else 138),111,(186,221,61) if i<=step else (88,68,47))
            label(x,139,str(i)+"  "+name,17,mint if step==i else dim,step==i)
        if stage=="corners":
            x,y=controls.keyboard.x,controls.keyboard.y
            n=len(controls.points)
            l,t,w,h=viewport(frame)
            label(826,189,STEPS[n]+" köşe" if n<4 else "Seçimi kontrol edin",26,white,True)
            if n<4:
                label(826,222,f"{n+1} / 4    Oklarla ayarlayın, Enter ile seçin.",18,mint,True)
                # İmleç kenara yakınken de örnek merkezini koru.
                xx,yy=min(l+w-1,max(l,x)),min(t+h-1,max(t,y))
                crop=img[max(t,yy-27):min(t+h,yy+28),max(l,xx-27):min(l+w,xx+28)]
                pad=cv2.copyMakeBorder(crop,max(0,t-yy+27),max(0,yy+28-t-h),
                    max(0,l-xx+27),max(0,xx+28-l-w),cv2.BORDER_REPLICATE)
                patch=cv2.resize(pad,(221,221))
                mask=np.zeros((221,221),np.uint8)
                cv2.circle(mask,(110,110),108,255,-1)
                cv2.copyTo(patch,mask,img[244:465,915:1136])
                cv2.circle(img,(1025,354),109,(195,224,67,255),2,cv2.LINE_AA)
                Controls.cursor(img,1025,354)
                label(1158,451,"4×",19,mint,True)
                label(826,503,"Enter ile sıradaki köşeye geçin.",19,white)
                label(826,531,"Geri almak için Backspace kullanın.",19,white)
                if not controls.error:
                    block(826,583,"F6 ile normal görünüme dönün. Noktalarınız korunur." if controls.boost else "F6 ile silik kenarları belirginleştirin.",18,blue)
            else:
                label(826,224,"4 / 4    "+("Hizalama önerisi" if controls.aligned else "Elle seçim"),19,mint,True)
                block(826,273,"Çizgiler kenarlara oturduysa Enter ile onaylayın. F4 elle seçtiğiniz noktalara döner." if controls.aligned else "Çizgileri kontrol edin. F4 ile hizalayın veya F7 ile son seçimi geri alın.",19)
                if not controls.error:block(826,394,"Enter ile onaylayana kadar kâğıdı yerinde bırakın.",18,blue)
            pts=controls.points
            if controls.aligned:
                H,W=frame.shape[:2]
                pts=[[round(l+(a+.5)*w/W-.5),round(t+(b+.5)*h/H-.5)] for a,b in controls.aligned]
            if n>1:
                for thickness,col in [(4,(32,28,10,255)),(2,(158,246,32,255))]:
                    cv2.polylines(img,[np.int32(pts)],n==4,col,thickness,cv2.LINE_AA)
            for j,(a,b) in enumerate(pts):
                cv2.circle(img,(a,b),6,(30,36,23,255),-1)
                cv2.circle(img,(a,b),4,(139,248,64,255),-1)
                dx=19 if a<l+w/2 else -19
                dy=19 if b<t+h/2 else -19
                cv2.circle(img,(a+dx,b+dy),12,(51,39,21,255),-1)
                label(a+dx-5,b+dy+5,str(j+1),15,white,True)
        elif err or frame is None:
            label(826,197,"Kamera kontrolü",27,white,True)
            block(826,252,err or "Kamera bağlantısını kontrol edin.",19,amber)
        elif step<3:
            empty=step==2
            label(826,193,"A4’ü kaldırın" if empty else "A4’ü yerleştirin",27,white,True)
            block(826,239,("Kâğıdı, parçaları ve ellerinizi çekin. Kamerayı oynatmayın." if empty else
                         "A4’ü yatay, düz ve sabit bırakın. Dört köşe de görünsün."),19)
            rect(833,311,1220,442,(57,42,26))
            if not empty:
                rect(948,326,1100,428,(236,242,237))
                label(993,388,"A4",34,(.09,.23,.35),True)
                for a,b in [(948,326),(1100,326),(1100,428),(948,428)]:
                    cv2.circle(img,(a,b),6,(172,238,57,255),-1)
            else:
                cv2.rectangle(img,(895,335),(1158,415),(157,130,95,255),2)
                label(954,383,"BOŞ YÜZEY",22,mint,True)
            if stage=="empty":
                block(826,487,"Masa boşsa aşağıdaki düğmeye tıklayın veya Enter’a basın.",18,mint)
            else:
                block(826,482,hint if hint and "/7" in hint else ("Boş masa otomatik kaydedilecek." if empty else "Otomatik algılama açık"),19,mint,2)
                block(826,545,"Kâğıt görünüyorsa tamamen kaldırın." if empty else "Elle seçim için Enter’a basın. Silik kenarlar belirginleşir.",18,blue,3)
        elif page:
            idx,off,edges=pages[page-1]
            label(826,193,f"Parça {idx} · Kenarlar",26,white,True)
            label(826,232,f"{len(edges)} kenar   ·   Milimetre   ·   {page}/{len(pages)}",18,dim)
            for j,length in enumerate(edges[off:off+12]):
                x,y=826+203*(j//6),285+52*(j%6)
                label(x,y,f"K{off+j+1}",17,dim,True)
                label(x+54,y,f"{length:.2f}".replace(".",","),22,mint,True)
            label(826,615,"Tab  ·  Sonraki parça" if page<len(pages) else "Tab  ·  Ölçümlere dön",18,blue,True)
        else:
            title="Ölçüm sonuçları" if stable and parts else "Ölçüme hazır" if stable else "Ölçülüyor"
            label(826,193,title,27,white,True)
            if stable and parts:
                label(826,231,f"{len(parts)} parça   ·   7 kararlı ölçüm",18,dim)
                for i,p in enumerate(parts[:4]):
                    y=284+79*i
                    dims=[p["outer_mm"]] if p.get("outer_mm") is not None else p.get("span_mm",[])
                    label(826,y,f"{i+1:02}",17,dim,True)
                    val=" × ".join(f"{d:.2f}".replace(".",",") for d in dims)
                    label(866,y,("Ø " if len(dims)==1 else "")+val+" mm",22,mint,True)
                    desc="İç çap adayı   {:.2f} mm".format(p["hole_mm"]).replace(".",",") if p.get("hole_mm") is not None else {"rectangle":"Dikdörtgen","round":"Daire","polygon":"Çokgen · Dış boyut"}.get(p.get("kind"),"Dış boyut")
                    label(866,y+27,desc,17,dim)
                label(826,614,"Tab  ·  Kenar listesi    /    K1, K2… (mm)" if pages else "İlk dört parça gösteriliyor." if len(parts)>4 else "Ölçüler A4 düzlemine aittir.",17,blue)
            else:
                block(826,248,"Parçayı A4 alanına koyun. Birden fazla parça varsa aralarında boşluk bırakın." if stable else "Ölçüm için parçayı sabit tutun ve elinizi çekin.",20)
                label(826,407,"Kamera yer değiştirdi mi?",20,white,True)
                block(826,449,"F9 ile A4 kurulumunu yeniden başlatın.",18,mint)
        rect(32,669,1247,670,(74,56,35))
        if stage=="corners":
            label(32,702,"SABİT KARE    /    "+("Kenar görünümü" if controls.boost else "Normal görünüm"),17,mint,True)
            label(463,702,"Backspace  Geri     Enter  Seç / onayla     F9  Baştan",17,dim)
        else:
            label(32,702,"Kamera   "+str(s.get("camera_fps",0))+" FPS",17,dim)
            label(247,702,"Önizleme   "+str(s.get("preview_fps","–"))+" FPS",17,dim)
            label(493,702,"Analiz   "+str(s.get("analysis_fps",0))+" Hz",17,dim)
            label(752,702,"TIDL + CPU" if "TIDL" in s.get("provider","") else "CPU",17,mint,True)
        if controls:
            if controls.error:
                y=370 if stage=="corners" and len(controls.points)==4 else 465 if stage=="empty" else 545
                rect(810,y,1240,y+82,(44,33,21))
                block(826,y+22,controls.error,17,amber,3)
            if not controls.visible():label(967,702,"USB fare veya klavye takın",16,amber)
            else:label(1010,702,"Oklar + Enter  /  Fare",16,dim)
            for l,t,r,b,name,op in controls.buttons():
                hover=controls.visible() and l<=controls.keyboard.x<=r and t<=controls.keyboard.y<=b
                active=op in ("accept","empty") or (op=="boost" and controls.boost)
                rect(l,t,r,b,(179,224,69) if active else (113,90,40) if hover else (78,58,34))
                if hover:cv2.rectangle(img,(l,t),(r,b),(205,246,137,255),2)
                label(l+13,(t+b)//2+7,name,18,(.03,.14,.19) if active else white,True)
            if video and controls.visible():
                controls.cursor(img,controls.keyboard.x,controls.keyboard.y)
        flush(surf)
    finally:
        destroy(cr)
        release(surf)
    return img


def select_source(display,controls,items):
    from kaynaklar import discover,choices
    from hdmi_kontrol import LEFT
    keyboard=controls.keyboard
    keyboard.picking=True
    pos=0
    previous=None
    refresh=time.monotonic()+2
    try:
        while STATUS.read_text().strip()=="connected":
            if time.monotonic()>=refresh:
                updated=choices(discover())
                refresh=time.monotonic()+2
                if updated!=items:
                    current=items[pos] if items else None
                    pos=updated.index(current) if current in updated else 0
                    items=updated
                    previous=None
            key=(pos,keyboard.x,keyboard.y,controls.visible())
            if previous!=key:
                display.draw(render(None,{"sources":items,"index":pos},controls))
                if previous is None or previous[0]!=pos:
                    print("Seçim · "+items[pos]["name"]+" · Oklar / Enter" if items else "Kamera bekleniyor.",flush=True)
                previous=key
            for code,x,y in keyboard.poll():
                if code==LEFT and (x,y)==(900,44):
                    refresh=0
                    continue
                if not items:continue
                idx=None
                if code in (103,105):pos=(pos-1)%len(items)
                elif code in (108,106,15):pos=(pos+1)%len(items)
                elif code in (28,66):idx=pos
                elif code==LEFT and 54<=x<=760 and 168<=y<630 and (y-168)%77<=62:
                    idx=pos//6*6+(y-168)//77
                if idx is not None and idx<len(items):
                    if items[idx] in choices(discover()):return items[idx]
                    refresh=0
            time.sleep(.035)
        raise KeyboardInterrupt
    finally:keyboard.picking=False


def main():
    from kaynaklar import arguments,MultiCamera
    config=arguments()
    cv2.setNumThreads(2)
    display = Screen()
    controls = Controls()
    station = None
    try:
        if isinstance(config,list):
            config=select_source(display,controls,config)
        display.draw(render(None,{"camera_error":"Kamera ve model başlatılıyor…"}))
        from ai_maske import Segmenter
        from istasyon import Station
        model = Segmenter(ROOT/"model/nesne-maske.onnx")
        station = Station(MultiCamera(config),None,model)
        station.update("auto",{})
        station.start()
        seq = 0
        last_ui=0
        key=None
        count=0
        rate=None
        tick=time.monotonic()
        last_log=tick-30
        prior_manual=None
        last_message=None
        next_report=0
        report=os.getenv("GEMMETRIC_TERMINAL")=="1" and (not os.isatty(1) or os.ttyname(1).startswith("/dev/pts/"))
        while STATUS.read_text().strip()=="connected":
            start=time.monotonic()
            try:
                seq,frame=station.stream_frame(seq)
            except RuntimeError:
                frame=None
            if station.previous_connection!=station.camera.connection:
                # Önceki kameranın sonucu veya elle seçilmiş köşeleri gösterilmez.
                controls.reset()
                display.draw(render(frame,{"auto":"Kamera değişti. A4 yerleştirin.","provider":model.backend}))
                key=None
                continue
            controls.update(station)
            status=station.status()
            if report:
                message=controls.error or status.get("camera_error") or status.get("error")
                if not message:
                    if controls.stage=="corners":
                        message=f"A4 köşeleri {len(controls.points)}/4 · "+("4 hizalamayı değiştir, Enter onayla" if len(controls.points)==4 else "Enter seç, Backspace geri al")
                    elif controls.stage=="empty":message="2/3 A4’ü kaldırın. Boş masayı Enter ile kaydedin."
                    elif status.get("auto_empty"):message="2/3 A4’ü kaldırın. Boş masa otomatik kaydedilecek."
                    elif status.get("auto"):message="1/3 A4 yerleştirin. Elle seçim için Enter."
                    else:message="3/3 Ölçüm · Parçayı sabit tutun."
                if message!=last_message:
                    print(message)
                    last_message=message
                if (message.startswith("3/3") and start>=next_report and status.get("samples",0)>=7
                    and not any(status.get(k) for k in ("moving","held","checking","settling"))):
                    for i,p in enumerate(status.get("parts",[]),1):
                        v=p.get("outer_mm")
                        print(i,"Ø %.2f mm"%v if v is not None else " × ".join("%.2f"%d for d in p.get("span_mm",[]))+" mm")
                        if p.get("edges_mm"):
                            print("  Kenarlar (mm)","  ".join(f"K{j} {v:.2f}" for j,v in enumerate(p["edges_mm"],1)))
                    next_report=start+2
            source=station.camera.source
            status["source"]=station.camera.name
            if frame is None:
                controls.reset()
            if controls.photo is not None or frame is None:
                status["preview_fps"]="–"
                manual_key=(id(controls.photo),controls.keyboard.x,controls.keyboard.y,controls.visible(),controls.boost,str(controls.points),str(controls.aligned),controls.error,status.get("camera_error"))
                if manual_key!=prior_manual or start-last_ui>.5:
                    display.draw(render(controls.photo,status,controls))
                    prior_manual=manual_key
                    last_ui=start
                key=None
                tick=time.monotonic()
                rate=None
                count=0
                continue
            prior_manual=None
            elapsed=time.monotonic()-tick
            if elapsed>=3:
                rate=round(count/elapsed,1)
                if tick-last_log>=30 and not os.getenv("GEMMETRIC_TERMINAL"):
                    print("Önizleme FPS",rate,"Kamera FPS",status["camera_fps"],flush=True)
                    last_log=tick
                tick=time.monotonic()
                count=0
            status["preview_fps"]=rate if rate is not None else "–"
            current=(source,frame.shape,controls.page,controls.stage,controls.error,controls.visible(),status.get("auto"),status.get("auto_empty"),
                     status.get("revision"),status.get("moving"),status.get("held"),status.get("samples"),
                     status.get("error"),str(status.get("parts")))
            ui=None
            if current!=key or start-last_ui>.35:
                ui=render(frame,status,controls,video=False)
                last_ui=start
                key=current
            display.preview(frame,controls,ui)
            count+=1
    finally:
        if station is not None:
            station.close()
        controls.keyboard.close()
        display.close()


if __name__=="__main__":
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        pass
