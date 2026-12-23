"""V17 yerel aygıt filtresi, video ve HTTP MJPEG denemesi."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread
from tempfile import TemporaryDirectory
from unittest.mock import patch
import time
from pathlib import Path
import cv2
import numpy as np
from hdmi import render
from hdmi_kontrol import Controls
from kaynaklar import discover, choices, arguments, MultiCamera, gst_pipeline, normalize

def wait(test,seconds=8):
    until=time.monotonic()+seconds
    while not test():
        if time.monotonic()>until:raise AssertionError("Süre doldu")
        time.sleep(.025)

def devices(tmp):
    for num,name in enumerate(["C&M Wave5 VPU decoder","C&M Wave5 VPU encoder","UVC Camera","Metadata","CSI ISP","RAW"]):
        node=tmp/f"video{num}"
        node.mkdir()
        (node/"name").write_text(name)
    def listing(cmd,**kw):
        fmt={"2":"YUYV","4":"NV12","5":"RG10"}[cmd[2][-1]]
        from types import SimpleNamespace
        return SimpleNamespace(stdout=f"[0]: '{fmt}'\nSize: Discrete 640x480\n")
    with patch("kaynaklar.usb_devices",return_value=[2,3]),patch("kaynaklar.subprocess.run",side_effect=listing):
        rows=discover(tmp)
    assert [r["device"] for r in rows]==[2,4]
    assert rows[0]["size"]==(640,480)
    assert "YUY2" in gst_pipeline(rows[0]) and "NV12" in gst_pipeline(rows[1])
    with patch("kaynaklar.discover",return_value=rows):
        assert arguments(["--gst","2"])["kind"]=="gst"
        assert arguments(["--kamera","4"])["device"]==4
        assert len(arguments([]))==4
    c=Controls()
    c.keyboard.picking=True
    assert [x[0] for x in c.keyboard.terminal_keys(b"\x1b[B\r")]==[108,28]
    assert render(None,dict(sources=choices(rows),index=1),c).shape==(720,1280,4)
    c.keyboard.close()

def video(tmp):
    path=str(tmp/"test.avi")
    out=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*"MJPG"),20,(320,240))
    assert out.isOpened()
    for _ in range(22):out.write(np.full((240,320,3),105,np.uint8))
    out.release()
    cam=MultiCamera(arguments(["--video",path]))
    cam.start()
    try:
        wait(lambda:cam.seq>2)
        assert cam.latest().shape==(240,320,3)
        wait(lambda:cam.frame is None)
        assert "bitti" in cam.error
    finally:cam.close()

def mjpeg():
    jpeg=cv2.imencode(".jpg",np.full((240,320,3),90,np.uint8))[1].tobytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type","multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                for _ in range(30):
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "+str(len(jpeg)).encode()+b"\r\n\r\n"+jpeg+b"\r\n")
                    time.sleep(.035)
            except OSError:pass
    with ThreadingHTTPServer(("127.0.0.1",0),Handler) as srv:
        t=Thread(target=srv.serve_forever,daemon=True)
        t.start()
        cam=MultiCamera(arguments(["--akis",f"http://127.0.0.1:{srv.server_port}/video"]))
        cam.start()
        try:
            wait(lambda:cam.seq>0)
            assert abs(cam.latest().mean()-90)<3
            wait(lambda:cam.frame is None)
            wait(lambda:cam.connection>=2)
        finally:
            cam.close()
            srv.shutdown()
            t.join()
        assert not cam.thread.is_alive()

if __name__=="__main__":
    assert normalize(np.zeros((1080,1920,3),np.uint8)).shape==(720,1280,3)
    with TemporaryDirectory() as td:
        devices(Path(td))
        video(Path(td))
        mjpeg()
    print("V17 OK")
