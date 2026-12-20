#!/usr/bin/env python3
"""
Yer istasyonunda canli super cozunurluk (x2): gelen goruntuyu 480x360'a getirir, QuickSR modeli ile
960x720'ye buyutur. Varsayilan: solda klasik buyutme (bicubic), sagda yapay zeka, yan yana.
Ham RGB kareleri stdout'a yazar; ffplay gosterir (src/sr_goster.sh).

  sudo bash -c '. /opt/t3-edgeai-env; python3 src/sr_izle.py' | ffplay -f rawvideo ...

Model C7x/MMA hizlandiricisinda (TIDL) calisir; derlenmis dosyalar yoksa CPU'ya duser (yavas).
"""
import argparse, os, subprocess, sys, tempfile, threading, time
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 480, 360


def oturum(model, artifacts):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if os.path.isdir(artifacts) and "TIDLExecutionProvider" in ort.get_available_providers():
        try:
            s = ort.InferenceSession(model, sess_options=so,
                                     providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                     provider_options=[{"artifacts_folder": artifacts}, {}])
            return s, "C7x (TIDL)"
        except Exception as e:
            print(f"TIDL acilamadi ({e}); CPU", file=sys.stderr)
    return ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"]), "CPU"


try:
    import cv2
    def _buyut(p, w, h): return cv2.resize(p, (w, h), interpolation=cv2.INTER_CUBIC)
except ImportError:
    from PIL import Image
    def _buyut(p, w, h): return np.asarray(Image.fromarray(p).resize((w, h), Image.BICUBIC))


def bicubic(planlar, w, h):
    """Duzlemsel (3, H, W) uint8 -> (3, h, w) bicubic."""
    return np.stack([_buyut(np.ascontiguousarray(p), w, h) for p in planlar])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", default=os.path.join(KOK, "model", "sr", "quicksr_x2_360x480.onnx"))
    a.add_argument("--artifacts", default=os.path.join(KOK, "model", "sr", "artifacts"))
    a.add_argument("--mod", choices=["yanyana", "sr"], default="yanyana")
    a.add_argument("--port", type=int, default=5610)
    a = a.parse_args()

    s, nerede = oturum(a.model, a.artifacts)
    giris = s.get_inputs()[0].name
    print(f"SR modeli: {nerede}", file=sys.stderr)

    sdp = tempfile.NamedTemporaryFile("w", suffix=".sdp", delete=False)
    sdp.write(f"v=0\no=- 0 0 IN IP4 127.0.0.1\ns=g\nc=IN IP4 127.0.0.1\nt=0 0\n"
              f"m=video {a.port} RTP/AVP 96\na=rtpmap:96 H264/90000\n"); sdp.close()
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-fflags", "nobuffer", "-flags", "low_delay",
                           "-protocol_whitelist", "file,udp,rtp", "-i", sdp.name,
                           "-vf", f"scale={W}:{H}", "-pix_fmt", "gbrp", "-f", "rawvideo", "-"],
                          stdout=subprocess.PIPE, bufsize=0)

    son = {"kare": None, "no": 0}
    kilit = threading.Lock()

    def oku():                                   # hep en son kareyi tut: islem yavassa gecikme birikmesin
        n = W * H * 3
        while True:
            b = bytearray()
            while len(b) < n:
                p = ff.stdout.read(n - len(b))
                if not p:
                    return
                b += p
            with kilit:
                son["kare"] = np.frombuffer(bytes(b), np.uint8).reshape(3, H, W); son["no"] += 1   # G, B, R duzlemleri
    threading.Thread(target=oku, daemon=True).start()

    giris_tampon = np.empty((1, 3, H, W), np.float32)
    durum = "/tmp/gemstone_sr.txt"
    cikis = sys.stdout.buffer
    islenen, t0, sure_top, onceki_no = 0, time.time(), 0.0, 0
    while True:
        with kilit:
            img, no = son["kare"], son["no"]
        if img is None or no == onceki_no:
            time.sleep(0.003); continue
        onceki_no = no
        t = time.perf_counter()
        # gbrp (G,B,R duzlemleri) -> modelin bekledigi R,G,B; donusumler tek seferde, ara kopya yok
        np.multiply(img[[2, 0, 1]], 1.0 / 255.0, out=giris_tampon[0], casting="unsafe")
        y = s.run(None, {giris: giris_tampon})[0][0]
        np.clip(y, 0.0, 1.0, out=y); y *= 255.0; y += 0.5
        sr = y.astype(np.uint8)[[1, 2, 0]]                          # R,G,B -> G,B,R (ffplay gbrp)
        sure_top += time.perf_counter() - t
        if a.mod == "yanyana":
            kare = np.concatenate([bicubic(img, 2 * W, 2 * H), sr], axis=2)
        else:
            kare = sr
        try:
            cikis.write(np.ascontiguousarray(kare).tobytes()); cikis.flush()
        except BrokenPipeError:
            break
        islenen += 1
        if time.time() - t0 >= 1.0:
            try:
                with open(durum + ".tmp", "w") as f:
                    f.write(f"SOL: normal goruntu (yapay zekasiz buyutme)      SAG: yapay zeka x2, {nerede}\n"
                            f"{islenen / (time.time() - t0):.1f} FPS   model {1000 * sure_top / islenen:.1f} ms/kare")
                os.replace(durum + ".tmp", durum)
            except Exception:
                pass
            islenen, t0, sure_top = 0, time.time(), 0.0
    ff.terminate()


if __name__ == "__main__":
    main()
