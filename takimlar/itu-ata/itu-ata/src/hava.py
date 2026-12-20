#!/usr/bin/env python3
"""
HAVA (drone) tarafi: kamera -> 3 kademeli donanim kodlayici -> secici -> UDP/RTP -> yer istasyonu

Kullanim:
    sudo python3 hava.py <YER_ISTASYONU_IP>
    sudo python3 hava.py <YER_ISTASYONU_IP> --kademe 1      (baslangic kademesi)
    sudo python3 hava.py <YER_ISTASYONU_IP> --n 2           (sadece ilk 2 kademe)

Kademeler (0 = en iyi):
    0: 1280x960  4000 kbps
    1:  640x480  1500 kbps
    2:  480x360   600 kbps
Yer istasyonu UDP 5700 portuna "KADEME n" yollayarak kademeyi degistirir.
Gecis, yeni kademenin anahtar karesi (SPS/IDR) geldigi anda yapilir; RTP basligi
(SSRC, sira no, zaman damgasi) tek bir akis gibi gorunecek sekilde yeniden yazilir.
"""
import argparse, os, select, signal, socket, struct, subprocess, sys, time

KADEMELER = [  # (genislik, yukseklik, kbps)
    (1280, 960, 4000),
    (640, 480, 1500),
    (480, 360, 600),
]
YEREL_PORT0 = 5601          # kademe i -> 127.0.0.1:(5601+i)
KONTROL_PORT = 5700         # yer istasyonundan komut
ONAY_PORT = 5701            # yer istasyonuna onay
GOP = 15                    # anahtar kare araligi (kare) -> gecis en fazla ~0.5 sn bekler
SSRC = 0x47454D53           # "GEMS"


def wifi_rssi(arayuz="wlan0"):
    try:
        with open("/proc/net/wireless") as f:
            for satir in f:
                if satir.strip().startswith(arayuz + ":"):
                    return float(satir.split()[3].rstrip("."))
    except Exception:
        pass
    return float("nan")


def boru_hatti():
    kaynak = (
        "v4l2src device=/dev/video-imx219-cam0 io-mode=dmabuf-import ! "
        "queue leaky=2 max-size-buffers=2 ! "
        "video/x-bayer,width=1640,height=1232,format=rggb10,framerate=30/1 ! "
        "tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI "
        "dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss_10b_1640x1232.bin format-msb=9 "
        "sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a_10b_1640x1232.bin "
        "sink_0::device=/dev/v4l-imx219-subdev0 ! "
        "video/x-raw,format=NV12 ! tiovxmultiscaler name=ms "
    )
    dallar = ""
    for i, (w, h, kbps) in enumerate(KADEMELER):
        dallar += (
            f"ms. ! queue max-size-buffers=2 leaky=2 ! video/x-raw,width={w},height={h} ! "
            f"v4l2h264enc extra-controls=\"controls,frame_level_rate_control_enable=1,"
            f"video_bitrate={kbps * 1000},video_gop_size={GOP}\" ! "
            f"video/x-h264,profile=main ! h264parse config-interval=-1 ! "
            f"rtph264pay config-interval=-1 pt=96 mtu=1200 ! "
            f"udpsink host=127.0.0.1 port={YEREL_PORT0 + i} sync=false "
        )
    return kaynak + dallar


def anahtar_kare_mi(rtp):
    """RTP paketi bir anahtar karenin (SPS / IDR) baslangici mi?"""
    if len(rtp) < 14:
        return False
    cc = rtp[0] & 0x0F
    off = 12 + 4 * cc
    if rtp[0] & 0x10 and len(rtp) >= off + 4:            # baslik uzantisi
        off += 4 + 4 * struct.unpack_from("!H", rtp, off + 2)[0]
    if len(rtp) <= off + 1:
        return False
    nal = rtp[off] & 0x1F
    if nal in (7, 5):                                     # SPS veya tek parca IDR
        return True
    if nal == 24 and len(rtp) > off + 3:                  # STAP-A: ilk NAL
        return (rtp[off + 3] & 0x1F) in (7, 5)
    if nal == 28:                                         # FU-A: baslangic parcasi + IDR
        fu = rtp[off + 1]
        return bool(fu & 0x80) and (fu & 0x1F) == 5
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("yer_ip")
    ap.add_argument("--port", type=int, default=5600)
    ap.add_argument("--kademe", type=int, default=1)
    ap.add_argument("--n", type=int, default=3, help="kac kademe calissin (1-3); kodlayici sorun cikarirsa 2 dene")
    a = ap.parse_args()
    del KADEMELER[max(1, min(a.n, 3)):]

    if os.geteuid() != 0:
        sys.exit("sudo ile calistir: sudo python3 hava.py <YER_IP>")

    print("Kamera hazirlaniyor...")
    if subprocess.call(["/usr/local/bin/kamera-hazirla"]) != 0:
        sys.exit("HATA: kamera-hazirla basarisiz (kamera kablosunu kontrol et)")

    gst = subprocess.Popen(
        ["bash", "-c", ". /opt/t3-edgeai-env >/dev/null 2>&1; exec gst-launch-1.0 -q " + boru_hatti()],
        preexec_fn=os.setsid)

    giris = []
    for i in range(len(KADEMELER)):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", YEREL_PORT0 + i))
        giris.append(s)
    kontrol = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    kontrol.bind(("0.0.0.0", KONTROL_PORT))
    cikis = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    hedef = (a.yer_ip, a.port)

    aktif = None                 # su an gonderilen kademe
    bekleyen = max(0, min(a.kademe, len(KADEMELER) - 1))
    seq = 0
    son_ts = 0
    ts_fark = 0
    gonderilen = 0
    son_rapor = time.time()

    def bitir(*_):
        try:
            os.killpg(os.getpgid(gst.pid), signal.SIGINT)
        except Exception:
            pass
        sys.exit(0)
    signal.signal(signal.SIGINT, bitir)
    signal.signal(signal.SIGTERM, bitir)

    print(f"Yayin -> {hedef[0]}:{hedef[1]}   baslangic kademesi {bekleyen}   (durdurmak: Ctrl+C)")
    while True:
        if gst.poll() is not None:
            sys.exit("HATA: gst-launch kapandi (kamera/kodlayici hatasi, yukaridaki mesaja bak)")
        hazir, _, _ = select.select(giris + [kontrol], [], [], 0.5)
        for s in hazir:
            if s is kontrol:
                msj, kim = kontrol.recvfrom(256)
                p = msj.decode(errors="ignore").split()
                if len(p) == 2 and p[0] == "KADEME" and p[1].isdigit():
                    k = min(int(p[1]), len(KADEMELER) - 1)
                    if k != aktif and k != bekleyen:
                        bekleyen = k
                        print(f"[komut] kademe {k} istendi, anahtar kare bekleniyor...")
                continue
            i = giris.index(s)
            rtp = bytearray(s.recv(2048))
            if len(rtp) < 12:
                continue
            if bekleyen is not None and i == bekleyen and anahtar_kare_mi(rtp):
                ts_in = struct.unpack_from("!I", rtp, 4)[0]
                ts_fark = ((son_ts + 3000) - ts_in) & 0xFFFFFFFF if aktif is not None else 0
                aktif, bekleyen = i, None
                w, h, kbps = KADEMELER[aktif]
                print(f"[gecis] kademe {aktif}: {w}x{h} {kbps} kbps")
                cikis.sendto(f"ONAY {aktif}".encode(), (a.yer_ip, ONAY_PORT))
            if i != aktif:
                continue
            ts = (struct.unpack_from("!I", rtp, 4)[0] + ts_fark) & 0xFFFFFFFF
            struct.pack_into("!HII", rtp, 2, seq, ts, SSRC)
            seq = (seq + 1) & 0xFFFF
            son_ts = ts
            cikis.sendto(rtp, hedef)
            gonderilen += 1
        if time.time() - son_rapor >= 1:
            rssi = wifi_rssi()
            if aktif is not None:
                cikis.sendto(f"DURUM {aktif} {rssi:.0f}".encode(), (a.yer_ip, ONAY_PORT))
            print(f"kademe {aktif}  rssi {rssi:.0f} dBm  gonderilen paket/sn: {gonderilen}")
            gonderilen = 0
            son_rapor = time.time()


if __name__ == "__main__":
    main()
