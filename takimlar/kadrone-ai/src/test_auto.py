"""Replay supplied camera images through the automatic calibration state machine."""
from tempfile import TemporaryDirectory
import time
import threading
from istasyon import Station
from pathlib import Path
import cv2
import numpy as np
from test_hdmi import scenes
from auto_a4 import AutoA4, detect_live, detect

def main():
    cv2.setNumThreads(2)
    for w in (640,1280):
        b,r,a=scenes(w)
        if w==640:
            ok,buf=cv2.imencode(".jpg",a,[cv2.IMWRITE_JPEG_QUALITY,95])
            assert ok
            decoded=cv2.imdecode(buf,cv2.IMREAD_COLOR)
            assert np.max(np.linalg.norm(detect_live(decoded)-detect(a),axis=1))<3
        auto=AutoA4()
        for n in range(10):
            assert auto.step(r,n*.2) is None and auto.points is None
        for n in range(10,20):
            assert auto.step(a,n*.2) is None
        assert auto.points is not None
        for n in range(20,30):
            assert auto.step(r,n*.2) is None
        for n in range(30,40):
            ready=auto.step(b,n*.2)
            if ready is not None: break
        assert ready is not None
        print(w,'OK')
    with TemporaryDirectory() as folder:
        path=Path(folder)/'test.npz'
        st=Station(0,path)
        st.update("auto",{})
        st.worker=threading.Thread(target=st.run,daemon=True)
        st.worker.start()
        try:
            for img in (a,b):
                started=time.monotonic()
                while time.monotonic()-started<40:
                    st.camera.publish(img)
                    time.sleep(.15)
                    if st.auto is None or (img is a and st.auto.points is not None):
                        break
                else:
                    raise AssertionError(st.status())
                print("Calibration phase (s)",round(time.monotonic()-started,2))
            assert st.auto is None and st.status()['calibrated']
            before=path.read_bytes()
            st.update("auto",{})
            st.update("cancel",{})
            assert path.read_bytes()==before
            assert np.allclose(Station(0,path).matrix,st.matrix)
            print('Calibration saved, reload and cancellation OK')
        finally:
            st.close()
if __name__=='__main__':
    main()
