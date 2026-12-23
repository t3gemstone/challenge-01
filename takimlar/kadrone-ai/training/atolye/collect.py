"""Windows kamera veya fotograflardan veri toplama ve poligon etiketleme."""
import argparse
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from PIL import Image, ImageOps
from dataset import SPLITS, EXTENSIONS, group_dir, pairs

def save_rgb(image, group):
    target = group / "images" / (uuid4().hex[:16] + ".png")
    image.convert("RGB").save(target)
    print("Kaydedildi:", target)
    return target

def capture(a):
    group = group_dir(a.root, a.split, a.part)
    cap = cv2.VideoCapture(a.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError("Kamera acilamadi. --camera 1 deneyin veya baska kamera kullanan programlari kapatin.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        count = 0
        window = "GemMetric - SPACE: kaydet / Q: cik"
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Kamera goruntusu okunamadi.")
            view = frame.copy()
            cv2.putText(view, f"{a.split}/{a.part} | {count} | SPACE kaydet, Q cik", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 240, 255), 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(25) & 255
            if key == 32:
                save_rgb(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), group)
                count += 1
            elif key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
        print("Bu oturumda cekilen:", count)
    finally:
        cap.release()
        cv2.destroyAllWindows()

def add(a):
    group = group_dir(a.root, a.split, a.part)
    source = Path(a.source)
    files = [source] if source.is_file() else sorted(p for p in source.glob("*") if p.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError("Goruntu bulunamadi.")
    for path in files:
        with Image.open(path) as im:
            save_rgb(ImageOps.exif_transpose(im), group)

def label(a):
    if a.split=="test" and a.proposals:
        raise ValueError("Test etiketleri otomatik taslaktan onaylanamaz.")
    items = pairs(a.root, a.split, require_masks=False)
    if a.part:
        items = [item for item in items if item[2] == a.part.lower()]
    if not a.edit:
        items = [item for item in items if not item[1].exists()]
    if not items:
        print("Etiketlenecek goruntu yok.")
        return
    window = "GemMetric maske etiketleme"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        for index, (image_path, mask_path, part) in enumerate(items, 1):
            with Image.open(image_path) as im:
                rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            h, w = frame.shape[:2]
            s = min(1., 1050 / w, 650 / h)
            vw, vh = max(1, round(w*s)), max(1, round(h*s))
            base = cv2.resize(frame, (vw, vh))
            mask = np.zeros((h, w), np.uint8)
            if a.edit and mask_path.exists():
                with Image.open(mask_path) as m:
                    mask = np.array(m.convert("L"))
                if mask.shape != (h,w):
                    raise ValueError(f"Maske boyutu uyusmuyor: {mask_path}")
            draft_path = image_path.parent.parent / "proposals" / (image_path.stem + ".png")
            from_draft = bool(a.proposals and draft_path.exists() and not mask_path.exists())
            if from_draft:
                with Image.open(draft_path) as m:
                    draft = np.array(m.convert("L"))
                if draft.shape != (h,w) or not set(np.unique(draft).tolist()).issubset({0,255}):
                    raise ValueError(f"Gecersiz taslak maske: {draft_path}")
                mask = draft.copy()
            points = []
            fill = 255
            changed = bool(a.edit and mask_path.exists()) or (from_draft and bool(mask.any()))
            history = []
            def mouse(event,x,y,flags,param):
                if not (0 <= x < vw and 0 <= y < vh):
                    return
                if event == cv2.EVENT_LBUTTONDOWN:
                    points.append((min(w-1, int(x*w/vw)), min(h-1,int(y*h/vh))))
                elif event == cv2.EVENT_RBUTTONDOWN and points:
                    points.pop()
            cv2.setMouseCallback(window, mouse)
            while True:
                preview = base.copy()
                small = cv2.resize(mask, (vw,vh), interpolation=cv2.INTER_NEAREST)
                color = np.zeros_like(preview)
                color[:] = (30,200,30)
                preview[small>0] = cv2.addWeighted(preview,.55,color,.45,0)[small>0]
                pts = np.array([(round(x*vw/w),round(y*vh/h)) for x,y in points], np.int32)
                if len(pts)>1: cv2.polylines(preview,[pts],False,(0,220,255),2)
                for p in pts: cv2.circle(preview,tuple(p),3,(0,220,255),-1)
                canvas = cv2.copyMakeBorder(preview,0,86,0,max(0,850-vw),cv2.BORDER_CONSTANT,value=(25,25,25))
                lines = [f"{index}/{len(items)} {part} | {'TASLAK - KONTROL ET' if from_draft else 'ELLE'} | {'NESNE' if fill else 'DELIK'}",
                         "Sol tik: nokta | Sag tik: geri | ENTER: poligonu uygula",
                         "H: delik/nesne | U: geri | R: temizle | B: bos | S: kaydet | N: atla | Q: cik"]
                for k, line in enumerate(lines):
                    cv2.putText(canvas,line,(5,vh+20+k*24),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1)
                cv2.imshow(window,canvas)
                key = cv2.waitKey(30)&255
                if key in (ord("q"),27) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1: return
                if key in (10,13) and len(points)>=3:
                    history.append(mask.copy())
                    cv2.fillPoly(mask,[np.array(points,np.int32)],fill)
                    points.clear(); changed=True
                elif key==ord("h"): fill=255-fill; points.clear()
                elif key==ord("u") and history: mask=history.pop(); changed=True
                elif key==ord("r"): mask[:]=0; points.clear(); history.clear(); changed=False
                elif key==ord("b"):
                    mask[:]=0; points.clear(); history.clear(); changed=True
                elif key==ord("n"): break
                elif key==ord("s"):
                    if points:
                        print("Once ENTER ile poligonu uygula."); continue
                    if not changed:
                        print("Once nesne poligonu ekle veya bos goruntu icin B bas."); continue
                    mask_path.parent.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(mask).save(mask_path)
                    print("Maske:",mask_path); break
    finally:
        cv2.destroyAllWindows()

def status(a):
    for split in SPLITS:
        items=pairs(a.root, split, require_masks=False)
        print(f"{split}: {len(items)} goruntu, {sum(m.is_file() for _,m,_ in items)} maske, {len(set(g for _,_,g in items))} fiziksel parca")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="dataset")
    sub=p.add_subparsers(dest="cmd",required=True)
    for name in ("capture","add"):
        c=sub.add_parser(name); c.add_argument("--split",choices=SPLITS,required=True); c.add_argument("--part",required=True)
        if name=="capture":
            c.add_argument("--camera",type=int,default=0); c.add_argument("--width",type=int,default=1280); c.add_argument("--height",type=int,default=720)
            c.set_defaults(func=capture)
        else:
            c.add_argument("--source",required=True); c.set_defaults(func=add)
    c=sub.add_parser("label"); c.add_argument("--split",choices=SPLITS,required=True); c.add_argument("--part"); c.add_argument("--edit",action="store_true"); c.add_argument("--proposals",action="store_true",help="Taslak maskeyi ac; S ile insan onayindan sonra kaydet"); c.set_defaults(func=label)
    c=sub.add_parser("status"); c.set_defaults(func=status)
    a=p.parse_args(); a.func(a)
if __name__=="__main__": main()
