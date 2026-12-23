"""Tarayicida canli onizleme (MJPEG). Kartta ekran olmadan, bilgisayardan http://<kart-ip>:8080 ile izlenir."""

from __future__ import annotations

import io
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image, ImageDraw, ImageFont

SAYFA = """<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Sifir Atik Asistani</title>
<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:0;padding:12px}
img{max-width:100%;border:2px solid #444}#d{font-size:1.4em;margin:8px}</style></head>
<body><h2>Sifir Atik Asistani - T3 Gemstone O1</h2><img src="/akis"><div id="d"></div>
<script>setInterval(()=>fetch('/durum').then(r=>r.json()).then(j=>{document.getElementById('d').textContent=j.metin||''}),500)</script>
</body></html>"""


def yazi_tipi(boyut: int):
    for yol in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(yol, boyut)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=boyut)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


class Onizleme:
    def __init__(self, port: int = 8080):
        self.jpeg = None
        self.durum = {"metin": "basliyor..."}
        self.kosul = threading.Condition()
        onizleme = self

        class Isleyici(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/akis"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        while True:
                            with onizleme.kosul:
                                onizleme.kosul.wait(timeout=2.0)
                                veri = onizleme.jpeg
                            if veri is None:
                                continue
                            self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(veri)).encode() + b"\r\n\r\n" + veri + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                elif self.path.startswith("/durum"):
                    veri = json.dumps(onizleme.durum, ensure_ascii=False).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(veri)
                else:
                    veri = SAYFA.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(veri)

        self.sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
        self.sunucu.daemon_threads = True
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()
        print(f"[onizleme] Tarayicida acin: http://{ip_adresi()}:{port}  (ya da http://192.168.7.2:{port})")

    def guncelle(self, goruntu: Image.Image, durum: dict | None = None):
        tampon = io.BytesIO()
        goruntu.save(tampon, format="JPEG", quality=75)
        with self.kosul:
            self.jpeg = tampon.getvalue()
            if durum is not None:
                self.durum = durum
            self.kosul.notify_all()


def ip_adresi() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "kart-ip"


def etiketle(goruntu: Image.Image, satirlar, kutu=None, renk=(0, 200, 80)) -> Image.Image:
    goruntu = goruntu.copy()
    ciz = ImageDraw.Draw(goruntu)
    if kutu:
        ciz.rectangle(kutu, outline=renk, width=3)
    yt = yazi_tipi(22)
    y = 8
    for satir in satirlar:
        try:
            en = ciz.textlength(satir, font=yt)
        except AttributeError:
            en = 13 * len(satir)
        ciz.rectangle((6, y - 2, 14 + en, y + 26), fill=(0, 0, 0))
        ciz.text((10, y), satir, fill=renk, font=yt)
        y += 30
    return goruntu
