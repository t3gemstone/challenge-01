#!/usr/bin/env python3
"""
YER ISTASYONU tarafi: UDP/RTP al -> ekranda goster -> her saniye baglanti olc ve kaydet
-> kayip riskini tahmin et -> drone'a kademe komutu yolla.

Kullanim:
    sudo python3 yer.py <DRONE_IP>                 (otomatik uyarlama)
    sudo python3 yer.py <DRONE_IP> --sabit 0       (kademe sabit; veri toplamak icin)
    sudo python3 yer.py <DRONE_IP> --ekransiz      (goruntu penceresi acmadan)
    sudo python3 yer.py <DRONE_IP> --sabit 0 --etiket uzaklasma   (kayit dosyasina senaryo adi)

Kayit: /home/gemstone/baglanti_kayit/kayit_<tarih>.csv  (kayip tahmin modelinin egitim verisi)
"""
import argparse, collections, csv, math, os, re, select, signal, socket, struct, subprocess, sys, time

ONAY_PORT = 5701
KONTROL_PORT = 5700
EKRAN_PORT = 5610
KADEME_SAYISI = 3
KADEME_ADI = ["1280x960 4000 kbps", "640x480 1500 kbps", "480x360 600 kbps"]
DURUM_DOSYA = "/tmp/gemstone_durum.txt"   # ffplay bu dosyayi videonun ustune yazar
KAYIT_DIZIN = os.environ.get("KAYIT_DIZIN", "/home/gemstone/baglanti_kayit")


def wifi_olc(arayuz):
    """(rssi_dBm, link_kalitesi) - /proc/net/wireless, yoksa iw."""
    try:
        with open("/proc/net/wireless") as f:
            for satir in f:
                if satir.strip().startswith(arayuz + ":"):
                    p = satir.split()
                    return float(p[3].rstrip(".")), float(p[2].rstrip("."))
    except Exception:
        pass
    try:
        o = subprocess.run(["iw", "dev", arayuz, "link"], capture_output=True, text=True, timeout=1).stdout
        m = re.search(r"signal:\s*(-?\d+)", o)
        if m:
            return float(m.group(1)), float("nan")
    except Exception:
        pass
    return float("nan"), float("nan")


def tahmin(oz):
    """Onumuzdeki birkac saniyede kayip riski (0-1).
    Simdilik elle ayarlanmis basit model; toplanan kayitlarla egitilen model buraya gelecek."""
    rssi = oz["rssi"] if not math.isnan(oz["rssi"]) else -60.0
    z = (0.25 * (-rssi - 70.0)            # sinyal zayifladikca risk artar
         + 0.8 * oz["kayip_ort"]          # son saniyelerin kayip yuzdesi
         + 0.3 * max(0.0, -oz["rssi_egim"])  # sinyal hizla dusuyorsa
         + 0.05 * oz["jitter_ms"])
    return 1.0 / (1.0 + math.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hava_ip")
    ap.add_argument("--port", type=int, default=5600)
    ap.add_argument("--sabit", type=int, default=None)
    ap.add_argument("--arayuz", default="wlan0")
    ap.add_argument("--ekransiz", action="store_true")
    ap.add_argument("--etiket", default="genel")
    ap.add_argument("--eski", action="store_true", help="egitilmis model yerine eski elle yazilmis formulu kullan")
    a = ap.parse_args()

    # Egitilmis kayip tahmin modeli (kayip_model.py + model.json bu dosyayla ayni klasorde)
    model = None; ozc = None; esik = 0.6
    if not a.eski:
        try:
            klasor = os.path.dirname(os.path.abspath(__file__))
            sys.path.insert(0, klasor)
            from kayip_model import Model, Ozellik
            aday = [os.path.join(klasor, "..", "model", "model.json"), os.path.join(klasor, "model.json")]
            model = Model(next(y for y in aday if os.path.exists(y)))
            ozc = Ozellik(); esik = model.esik
            print(f"Yapay zeka modeli yuklendi (esik {esik:.2f})")
        except Exception as e:
            print(f"UYARI: model yuklenemedi ({e}); eski formul kullaniliyor")
            model = None
    if model is None:
        print("Karar: eski formul")

    os.makedirs(KAYIT_DIZIN, exist_ok=True)
    yol = os.path.join(KAYIT_DIZIN, f"kayit_{a.etiket}_" + time.strftime("%Y%m%d_%H%M%S.csv"))
    kf = open(yol, "w", newline="")
    yaz = csv.writer(kf)
    yaz.writerow(["zaman", "etiket", "rssi_dbm", "hava_rssi_dbm", "link_kalite", "alinan_pkt", "kayip_pkt", "kayip_yuzde",
                  "jitter_ms", "kbps", "istenen_kademe", "onayli_kademe", "tahmin_risk"])

    ekran = None
    if not a.ekransiz:
        # Cozucu: once yazilim (avdec_h264), yoksa donanim (v4l2h264dec). OpenGL'siz pencere (ximagesink).
        cozucu = "avdec_h264" if subprocess.run(["gst-inspect-1.0", "avdec_h264"],
                                                 capture_output=True).returncode == 0 else "v4l2h264dec"
        boru = (f"udpsrc port={EKRAN_PORT} caps=\"application/x-rtp,media=video,clock-rate=90000,"
                f"encoding-name=H264,payload=96\" ! rtph264depay ! h264parse ! {cozucu} ! "
                f"videoconvert ! videoscale ! video/x-raw,width=1280,height=960 ! ximagesink sync=false")
        print(f"Ekran: {cozucu} + ximagesink")
        ekran = subprocess.Popen(["bash", "-c", "exec gst-launch-1.0 -q " + boru], preexec_fn=os.setsid)

    al = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    al.bind(("0.0.0.0", a.port))
    onay = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    onay.bind(("0.0.0.0", ONAY_PORT))
    gonder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    istenen = a.sabit if a.sabit is not None else 1
    onayli = None
    hava_rssi = float("nan")
    # olcum durumu
    ext_max = None
    alinan = 0; bayt = 0; pencere_ilk_ext = None
    jitter = 0.0; onceki = None
    kayip_gecmis = collections.deque(maxlen=3)
    rssi_gecmis = collections.deque(maxlen=4)
    iyi_sure = 0; son_degisim = 0.0; onceki_kademe = istenen
    sonraki = time.time() + 1.0

    def bitir(*_):
        if ekran:
            try: os.killpg(os.getpgid(ekran.pid), signal.SIGINT)
            except Exception: pass
        kf.close()
        print(f"\nKayit: {yol}")
        sys.exit(0)
    signal.signal(signal.SIGINT, bitir)
    signal.signal(signal.SIGTERM, bitir)

    print(f"Dinleniyor: UDP {a.port}  drone: {a.hava_ip}  mod: {'sabit ' + str(a.sabit) if a.sabit is not None else 'otomatik'}")
    print("zaman     rssi(yer/hava)  kayip%  jitter  kbps  kademe(ist/onay)  risk")
    while True:
        bekle = max(0.0, sonraki - time.time())
        hazir, _, _ = select.select([al, onay], [], [], bekle)
        for s in hazir:
            if s is onay:
                p = onay.recv(64).decode(errors="ignore").split()
                if len(p) >= 2 and p[0] in ("ONAY", "DURUM") and p[1].isdigit():
                    onayli = int(p[1])
                if len(p) == 3 and p[0] == "DURUM":
                    try: hava_rssi = float(p[2])
                    except ValueError: pass
                continue
            pkt = al.recv(2048)
            simdi = time.time()
            if len(pkt) < 12:
                continue
            gonder.sendto(pkt, ("127.0.0.1", EKRAN_PORT))   # ekran (ya da elle acilan pencere) icin
            seq, ts = struct.unpack_from("!HI", pkt, 2)
            # genisletilmis sira numarasi (16 bit tasmasi)
            if ext_max is None:
                ext_max = seq; pencere_ilk_ext = seq
            else:
                fark = (seq - (ext_max & 0xFFFF)) & 0xFFFF
                if fark < 0x8000:
                    ext_max += fark
            alinan += 1; bayt += len(pkt)
            # RFC 3550 jitter (90 kHz)
            if onceki is not None:
                dts = ((ts - onceki[1] + 0x80000000) & 0xFFFFFFFF) - 0x80000000
                d = (simdi - onceki[0]) * 90000.0 - dts
                jitter += (abs(d) - jitter) / 16.0
            onceki = (simdi, ts)

        if time.time() < sonraki:
            continue
        sonraki += 1.0
        # --- saniyelik olcum ---
        if ext_max is not None and pencere_ilk_ext is not None:
            beklenen = ext_max - pencere_ilk_ext + 1
            kayip = max(0, beklenen - alinan)
            pencere_ilk_ext = ext_max + 1
        else:
            beklenen, kayip = 0, 0
        kayip_yz = 100.0 * kayip / beklenen if beklenen > 0 else (100.0 if ext_max is not None else 0.0)
        kbps = bayt * 8 / 1000.0
        rssi, kalite = wifi_olc(a.arayuz)
        if not (-120 < rssi < 0): rssi = float("nan")   # -256 gibi gecersiz okumalar
        kayip_gecmis.append(kayip_yz)
        rssi_gecmis.append(rssi)
        egim = (rssi_gecmis[-1] - rssi_gecmis[0]) if len(rssi_gecmis) >= 2 and not math.isnan(rssi_gecmis[0]) and not math.isnan(rssi) else 0.0
        en_kotu = min([x for x in (rssi, hava_rssi) if -120 < x < 0], default=float("nan"))
        oz = {"rssi": en_kotu, "kayip_ort": sum(kayip_gecmis) / len(kayip_gecmis),
              "rssi_egim": egim, "jitter_ms": jitter / 90.0}
        if model is not None:
            # Kademe yeni yukseldiyse kodlayici hizlanana kadar (3 sn) verimi eski, dusuk hedefe gore olc;
            # yoksa gecis anindaki dusuk kbps model tarafindan "kopma basliyor" diye okunur.
            kad = onayli if onayli is not None else istenen
            if time.time() - son_degisim < 3.0:
                kad = max(kad, onceki_kademe)
            x = ozc.ekle(rssi, hava_rssi, kayip_yz, jitter / 90.0, kbps, kad, alinan)
            risk = model.risk(x)
        else:
            risk = tahmin(oz)

        # --- karar ---
        if a.sabit is None and time.time() - son_degisim > 3.0:
            if risk > 0.9 and istenen < KADEME_SAYISI - 1:          # kopma cok yakin: en dusuk kademeye atla
                onceki_kademe = istenen
                istenen = KADEME_SAYISI - 1; son_degisim = time.time(); iyi_sure = 0
            elif risk > esik and istenen < KADEME_SAYISI - 1:
                onceki_kademe = istenen
                istenen += 1; son_degisim = time.time(); iyi_sure = 0
            elif risk < esik / 3:
                iyi_sure += 1
                if iyi_sure >= 5 and istenen > 0:
                    onceki_kademe = istenen
                    istenen -= 1; son_degisim = time.time(); iyi_sure = 0
            else:
                iyi_sure = 0
        gonder.sendto(f"KADEME {istenen}".encode(), (a.hava_ip, KONTROL_PORT))

        yaz.writerow([f"{time.time():.1f}", a.etiket, rssi, hava_rssi, kalite, alinan, kayip, f"{kayip_yz:.2f}",
                      f"{jitter / 90.0:.2f}", f"{kbps:.0f}", istenen, onayli, f"{risk:.3f}"])
        kf.flush()
        print(f"{time.strftime('%H:%M:%S')}  {rssi:5.0f}/{hava_rssi:<5.0f}  {kayip_yz:6.1f}  {jitter / 90.0:6.1f}  {kbps:5.0f}"
              f"      {istenen}/{onayli}         {risk:.2f}")
        try:   # canli ekran yazisi (ffplay drawtext ile okunur)
            k = onayli if onayli is not None else istenen
            karar = "YZ modeli" if model is not None else "eski formul"
            if a.sabit is not None: karar = "sabit"
            with open(DURUM_DOSYA + ".tmp", "w") as f:
                f.write(f"Kademe {k}: {KADEME_ADI[k]}\nRisk ({karar}): {risk:.2f}\nKayip %{kayip_yz:.0f}  {kbps:.0f} kbps")
            os.replace(DURUM_DOSYA + ".tmp", DURUM_DOSYA)
        except Exception:
            pass
        alinan = 0; bayt = 0


if __name__ == "__main__":
    main()
