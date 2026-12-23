"""HDMI için A4 kalibrasyonu ve canlı parça ölçümü."""
from collections import deque
import threading
import time

import cv2
import numpy as np

from saha import alanda, SahaKaydi
from auto_a4 import AutoA4, bare_table, detect
from capture_usb import Camera, fps
from olc import a4_transform, annotate, measure, measurement_fields, project


def signature(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray,(240,180),interpolation=cv2.INTER_AREA).astype(np.float32)


def changed(a,b):
    diff=a-b
    # Compensate for mild auto-exposure swings before checking local change.
    diff-=np.median(diff[::5,::5])
    mask=np.uint8(np.abs(diff)>24)
    if cv2.countNonZero(mask)<7:
        return False
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    return bool(np.any(stats[1:,cv2.CC_STAT_AREA]>=7))


class MotionGate:
    def __init__(self):
        self.reference=None
        self.avg=None

    def update(self,frame):
        now=signature(frame)
        moving=self.reference is not None and changed(now,self.reference)
        if moving or self.reference is None:
            self.reference=now
            self.avg=frame.astype(np.float32)
        else:
            cv2.accumulateWeighted(frame,self.avg,.42)
        return moving


def valid_sheet(points,frame):
    sides=np.linalg.norm(points-np.roll(points,1,axis=0),axis=1)
    pair=(sides[:2]+sides[2:])/2
    return (min(sides)>30 and max(pair)/min(pair)<1.75 and max(pair)/min(pair)>1.13
            and np.all(np.abs(sides[:2]-sides[2:])<.32*pair)
            and cv2.contourArea(points)>.055*frame.shape[0]*frame.shape[1])


class Station:
    def __init__(self, device, calibration=None, segmenter=None):
        self.camera = device if isinstance(device,Camera) else Camera(device)
        self.auto=None
        self.pending=None
        self.analysis=deque(maxlen=20)
        self.overlay=None
        self.factor=1.0
        self.background = self.reference = self.matrix = None
        self.lock = threading.Lock()
        self.saha = SahaKaydi()
        self.calibration = calibration
        self.segmenter = segmenter
        self.revision = 0
        self.previous_connection=0
        self.result = None
        if calibration is not None and calibration.is_file():
            with np.load(calibration, allow_pickle=False) as saved:
                self.background = saved["background"]
                self.reference = saved["reference"]
                matrix = saved["matrix"]
                self.matrix = matrix
                self.factor=float(saved.get("factor",1.0))

    def start(self):
        self.camera.start()
        self.worker=threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def close(self):
        self.camera.close()
        self.worker.join(timeout=4)

    def save(self):
        if self.calibration is not None and self.background is not None and self.matrix is not None:
            temporary = self.calibration.with_suffix(".tmp")
            with temporary.open("wb") as file:
                np.savez_compressed(file, background=self.background, reference=self.reference,
                                    matrix=self.matrix,factor=self.factor)
            temporary.replace(self.calibration)

    def run(self):
        version = -1
        motion = MotionGate()
        settled = 0
        seq=0
        readings = StableMeasurements()
        while not self.camera.done.is_set():
            with self.lock:
                auto=self.auto
                current, matrix, empty, reference = (self.revision, self.matrix,
                                                     self.background, self.reference)
            if version != current:
                motion, settled, version = MotionGate(), 0, current
                self.saha.last = None
                self.analysis.clear()
                readings = StableMeasurements()
            try:
                # Kare ve bağlantı numarasını aynı kaynaktan oku.
                with self.camera.lock:
                    seq,frame = self.camera.next_frame(seq)
                    connection=self.camera.connection
                captured=time.monotonic()
                if self.previous_connection and connection!=self.previous_connection:
                    with self.lock:
                        self.background=self.reference=self.matrix=self.pending=None
                        self.result=self.overlay=None
                        self.auto=AutoA4()
                        self.factor=1.
                        self.revision+=1
                    self.previous_connection=connection
                    print("Kamera yeniden bağlandı. A4 kalibrasyonu yenileniyor.",flush=True)
                    continue
                self.previous_connection=connection
                if auto is not None:
                    ready=auto.step(frame,captured)
                    result=None
                    if ready is not None:
                        with self.lock:
                            if self.auto is not auto or self.revision!=version:
                                continue
                            old=self.background,self.reference,self.matrix,self.factor
                            self.background,self.reference,self.matrix=ready
                            self.factor=1.
                            try:
                                self.save()
                            except Exception:
                                self.background,self.reference,self.matrix,self.factor=old
                                raise
                            self.auto=None
                            self.result=self.overlay=None
                            self.revision+=1
                        continue
                elif matrix is None or empty is None:
                    result = None
                elif frame.shape != empty.shape or frame.shape != reference.shape:
                    result = {"error":"Kamera çözünürlüğü değişti. Kalibrasyonu yenile."}
                else:
                    moving = motion.update(frame)
                    settled = 0 if moving else settled+1
                    if moving:
                        readings = StableMeasurements()
                        result = {"moving":True}
                    elif settled < 2:
                        result = None
                    else:
                        image = cv2.convertScaleAbs(motion.avg)
                        result = self.measurement(image,empty,matrix,readings)
                        if version == self.revision:
                            self.saha.capture(result, image, empty, reference, matrix)
                        self.analysis.append(time.monotonic())
            except Exception as exc:
                result = {"error":str(exc)}
                motion, settled = MotionGate(), 0
                readings = StableMeasurements()
            with self.lock:
                if version == self.revision:
                    if (result and (result.get("checking") or result.get("settling"))
                            and self.overlay and self.result and self.result.get("parts")
                            and time.monotonic()-self.overlay[0]<.45
                            and not changed(signature(frame),self.overlay[3])):
                        self.result={**self.result,"held":True}
                        continue
                    self.overlay=None
                    if result and "_drawing" in result:
                        self.overlay=(time.monotonic(),*result.pop("_drawing"))
                    self.result = result

    def status(self):
        with self.lock:
            result = self.result
            hint=self.auto.msg if self.auto else None
            waiting_empty=bool(self.auto and self.auto.points is not None)
            background, calibrated = self.background is not None, self.matrix is not None
        response = {"auto":hint,"auto_empty":waiting_empty,"empty":background,"calibrated":calibrated,
                    "ai_enabled":self.segmenter is not None,
                    "provider":getattr(self.segmenter,"backend","OpenCV"),
                    "revision":self.revision}
        with self.camera.lock:
            frame=self.camera.frame
            response.update(camera_error=self.camera.error,camera_fps=fps(self.camera.times),analysis_fps=fps(self.analysis.copy()),
                            resolution=list(frame.shape[1::-1]) if frame is not None else [],
                            factor=self.factor)
        return {**response,**(result or {})}

    def stream_frame(self,seq):
        seq,frame=self.camera.next_frame(seq)
        overlay=self.overlay if self.previous_connection==self.camera.connection else None
        if overlay and time.monotonic()-overlay[0]<.55 and overlay[1].shape==frame.shape:
            _,drawing,mask,base=overlay
            if not changed(signature(frame),base):
                cv2.copyTo(drawing,mask,frame)
        return seq,frame

    def update(self, operation, data):
        with self.lock:
            if operation in ("auto","cancel"):
                self.pending=None
                self.auto=AutoA4() if operation=="auto" else None
                self.result=self.overlay=None
                self.revision+=1
                return {}
            if self.auto is not None and operation != "referans":
                raise ValueError("Önce otomatik kalibrasyonu bitirin veya iptal edin.")
            if operation == "kağıt":
                if self.pending is None:
                    raise ValueError("Önce A4 kağıdının görüntüsünü al.")
                points = np.float32(data.get("points"))
                if points.shape != (4, 2) or not np.isfinite(points).all():
                    raise ValueError("Dört köşeyi sırayla seç.")
                height, width = self.pending.shape[:2]
                if not (np.all(points >= 0) and np.all(points <= [width-1, height-1])
                        and cv2.isContourConvex(points) and cv2.contourArea(points, oriented=True) > 100):
                    raise ValueError("Köşeleri sol üstten başlayarak saat yönünde seç.")
                sides=np.linalg.norm(points-np.roll(points,1,axis=0),axis=1)
                pair=(sides[:2]+sides[2:])/2
                if (not valid_sheet(points,self.pending) or abs(max(pair)/min(pair)-297/210)>.10
                    or np.max(np.abs(sides[:2]-sides[2:])/pair)>.12
                    or cv2.contourArea(points)<.18*height*width):
                    raise ValueError("A4 oranı veya alanı uygun değil. Kamerayı dik tutup köşeleri kontrol et.")
                self.reference,self.pending=self.pending,None
                self.background=None
                self.factor=1.0
                self.matrix = a4_transform(points)
                if not np.isfinite(self.matrix).all() or np.linalg.matrix_rank(self.matrix) != 3:
                    self.matrix = None
                    raise ValueError("A4 geometrisi hesaplanamadı.")
                self.revision += 1
                self.result = None
                self.save()
                return
            if operation not in ("boş", "referans"):
                raise ValueError("Bilinmeyen kalibrasyon işlemi.")
            frame = self.camera.average()
            if operation == "boş":
                # Arka plandaki tek bir nesne bütün sonraki ölçümleri bozar.
                if self.matrix is not None:
                    if not bare_table(frame):
                        raise ValueError("Masa boş görünmüyor. A4’ü ve parçaları kaldırın. Düz, desensiz zemin kullanın.")
                try:
                    detect(frame)
                except (ValueError,cv2.error,np.linalg.LinAlgError):
                    pass
                else:
                    raise ValueError("A4 hâlâ görünüyor. Kâğıdı kaldırıp tekrar deneyin.")
                self.background = frame
                self.overlay=None
                self.revision += 1
                self.result = None
                self.save()
                return {}
            if operation == "referans":
                self.pending=frame
                self.auto=None
                self.overlay=self.result=None
                self.revision+=1

    def measurement(self, frame, empty, matrix, readings):
        parts = alanda(measure(frame, empty, matrix, self.segmenter), matrix)
        spacing = None
        if len(parts) == 2:
            a,b = project([p["center"] for p in parts],matrix)
            spacing = float(np.linalg.norm(a-b))
        if readings.positions and len(parts)==len(readings.positions):
            remaining=list(parts)
            ordered=[]
            for pos in readings.positions:
                j=min(range(len(remaining)),key=lambda k:np.linalg.norm(remaining[k]["center"]-pos))
                ordered.append(remaining.pop(j))
            parts=ordered
        if not readings.accept_count(tuple(p["kind"] for p in parts)):
            return {"checking":True}
        parts, spacing, samples = readings.update(parts, spacing)
        if samples<3:
            return {"settling":True}
        drawing=annotate(frame,parts,spacing)
        mask=cv2.cvtColor(cv2.absdiff(drawing,frame),cv2.COLOR_BGR2GRAY)
        return {"_drawing":(drawing,mask,signature(frame)),"center_distance_mm":spacing,
                "samples":samples,"parts":[measurement_fields(p) for p in parts]}


class StableMeasurements:
    """Stabilize dimensions across recent frames of the same stationary parts."""
    def __init__(self):
        self.poly_history = {}
        self.history = deque(maxlen=7)
        self.openings = deque(maxlen=7)
        self.positions = []
        self.outlines = []
        self.output = None
        self.types = []
        self.count = None
        self.pending_count = None

    def accept_count(self, count):
        # A brief loss of a contour must not immediately replace the current result.
        if self.count is None or count == self.count or count == self.pending_count:
            self.count, self.pending_count = count,None
            return True
        self.pending_count = count
        return False

    def update(self, parts, spacing):
        types = [p["kind"] for p in parts]
        positions = [np.asarray(p["center"]) for p in parts]
        if types != self.types or any(np.linalg.norm(a-b)>5
                                      for a,b in zip(positions,self.positions)):
            self.history.clear()
            self.output = None
            self.outlines = []
            self.poly_history.clear()
        self.positions, self.types = positions, types
        # Saat yönü ve başlangıç köşesi değişse bile K1 aynı fiziksel kenarda kalır.
        for i,part in enumerate(parts):
            if not part.get("edges_mm"):continue
            corners=np.asarray(part["outline"])
            lengths=np.asarray(part["edges_mm"])
            n=len(corners)
            previous=self.outlines[i] if i<len(self.outlines) else None
            if cv2.contourArea(np.float32(corners),oriented=True)<0:
                corners=corners[::-1].copy()
                lengths=np.roll(lengths[::-1],-1)
            shift=-int(np.argmin(corners.sum(axis=1)))
            if previous is not None and len(previous)==n:
                # Önceki ilk köşenin en yakın karşılığını bul.
                shift=-int(np.argmin(np.linalg.norm(corners-previous[0],axis=1)))
            corners=np.roll(corners,shift,axis=0)
            lengths=np.roll(lengths,shift)
            if part["kind"]=="polygon":
                history=self.poly_history.setdefault(i,deque(maxlen=7))
                if previous is None or len(previous)!=n or np.max(np.linalg.norm(corners-previous,axis=1))>7:
                    history.clear()
                history.append(lengths)
                lengths=np.median(history,axis=0)
            part["outline"]=corners
            part["edges_mm"]=lengths.tolist()
        self.outlines=[p["outline"] if p.get("edges_mm") else None for p in parts]
        # Use one consistent shape of values so all dimensions share the same time window.
        fields = [(i,k) for i,p in enumerate(parts)
                  for k in ("outer_mm","span_mm") if p.get(k) is not None]
        fields.extend((i,"edges_mm") for i,p in enumerate(parts) if p["kind"] == "rectangle")
        if spacing is not None:
            fields.append((-1,"spacing"))
        values = [np.asarray(spacing if i < 0 else parts[i][key],dtype=float)
                  for i,key in fields]
        if self.history and self.history[-1][0] != fields:
            self.history.clear()
            self.output = None
        # Bir karede kaybolan delik, dış çapın kararlılık geçmişini silmesin.
        if not self.history:
            self.openings.clear()
        self.openings.append([p.get("hole_mm") for p in parts])
        for i,part in enumerate(parts):
            if part.get("hole_mm") is None:
                continue
            radii=[v[i] for v in self.openings if v[i] is not None]
            middle=float(np.median(radii))
            if len(radii)*2<=len(self.openings) or abs(part["hole_mm"]-middle)>max(1.,.10*middle):
                part.pop("hole_mm",None)
                part["hole"]=None
            else:
                part["hole_mm"]=middle
        self.history.append((fields,values))
        if len(self.history) < 3:
            return parts,spacing,len(self.history)
        medians = [np.median([sample[j] for _,sample in self.history],axis=0)
                   for j in range(len(fields))]
        # Kısa süreli tekrarlanabilirlik, mutlak ölçüm belirsizliği değildir.
        for j,(i,key) in enumerate(fields):
            if i>=0 and key in ("span_mm","outer_mm"):
                values=np.array([sample[j] for _,sample in self.history])
                parts[i]["spread_mm"]=float(np.max(np.ptp(values,axis=0)))
        rounded = medians
        self.output = rounded
        for (i,key),value in zip(fields,rounded):
            if i < 0:
                spacing = float(value)
            else:
                parts[i][key] = value.tolist()
        return parts,spacing,len(self.history)
