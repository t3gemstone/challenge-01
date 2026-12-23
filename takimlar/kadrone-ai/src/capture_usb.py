import threading
import time
from collections import deque
import cv2
import numpy as np


def fps(times):
    if len(times)<2 or time.monotonic()-times[-1]>1.5:
        return 0
    return round((len(times)-1)/max(.001,times[-1]-times[0]),1)


class Camera:
    def __init__(self, device):
        self.device=device
        self.done=threading.Event()
        self.lock=threading.Condition()
        self.frame=self.error=None
        self.timestamp=0
        self.seq=0
        self.connection=0
        self.times=deque(maxlen=30)

    def start(self):
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def close(self):
        self.done.set()
        with self.lock:
            self.lock.notify_all()
        if hasattr(self,"thread"):
            self.thread.join(timeout=3)

    def latest(self):
        with self.lock:
            if self.frame is None or time.monotonic()-self.timestamp>1.5:
                raise RuntimeError(self.error or "Kamera bekleniyor")
            return self.frame.copy()

    def next_frame(self, previous):
        with self.lock:
            if not self.lock.wait_for(lambda:self.seq!=previous or self.done.is_set(),timeout=1.5):
                raise RuntimeError(self.error or "Yeni kare bekleniyor")
            if self.done.is_set():raise RuntimeError("Kamera kapandı")
            return self.seq,self.latest()

    def average(self):
        if not self.seq and self.frame is None:
            return self.latest()
        seq,first=self.next_frame(self.seq)
        total=first.astype(np.float32)
        base=cv2.resize(first,(160,120),interpolation=cv2.INTER_AREA)
        for _ in range(6):
            seq,frame=self.next_frame(seq)
            small=cv2.resize(frame,(160,120),interpolation=cv2.INTER_AREA)
            if frame.shape!=first.shape or np.mean(cv2.absdiff(base,small).max(2)>22)>.008:
                raise RuntimeError("Referans hareketli. Elini çekip ışık sabitlenince yeniden dene.")
            cv2.accumulate(frame,total)
        return cv2.convertScaleAbs(total,alpha=1/7)

    def publish(self,frame):
        with self.lock:
            self.frame=frame
            self.timestamp=time.monotonic()
            self.times.append(self.timestamp)
            self.seq+=1
            self.error=None
            self.lock.notify_all()

    def run(self):
        raise NotImplementedError("Kamera kaynağı bir alt sınıf tarafından sağlanır.")
