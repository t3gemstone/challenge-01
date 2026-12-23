"""Canlı drone dinleme: mikrofon -> her 0,5 s'de log-mel (CPU) + model (TIDL) -> son 2 s ortalaması > eşik -> ALARM.

Kartta : sudo bash -c 'source /opt/t3-edgeai-env && python3 src/dinle.py --cihaz plughw:1,0'
PC'de  : python src/dinle.py --cpu
Dosyadan (mikrofonsuz kart / deneme): python3 src/dinle.py --wav kayit.wav     (gerçek zamanlı akıtır)

Ses kaynağı: --wav verilmişse dosya; değilse sounddevice (kuruluysa) ya da ALSA `arecord` (kartta).
--kayit ile her pencerenin olasılığı CSV'ye yazılır. --led <ad> ile alarm sırasında /sys/class/leds/<ad>
yakılır (root gerekir; `ls /sys/class/leds` ile bakın).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cikarim  # noqa: E402
from akis import Akis, sinyal_olc
import ozellik  # noqa: E402
from cikarim import DroneModeli, KararVerici, wav_oku  # noqa: E402

SR = ozellik.ORNEKLEME_HIZI
P = ozellik.PENCERE_ORNEK
YESIL, KIRMIZI, SIFIRLA = "\033[32m", "\033[1;41;97m", "\033[0m"


def panel_gunlugu(rapor):
    """TIDL, Python akışlarını atlayıp süreç kapanırken bile doğrudan fd 1/2'ye yazar."""
    if os.name != "posix":
        return
    sys.stdout.flush()
    sys.stderr.flush()
    with tempfile.NamedTemporaryFile(prefix="tidl-", suffix=".log", delete=False,
                                     dir=rapor.parent if rapor else None) as gunluk:
        ekran = os.fdopen(os.dup(1), "w", encoding="utf-8")
        hata = os.fdopen(os.dup(2), "w", encoding="utf-8", buffering=1)
        os.dup2(gunluk.fileno(), 1)
        os.dup2(gunluk.fileno(), 2)
        # Python hata mesajları ve arayüz görünür kalır. Yerel günlükler kapanışa kadar ayrı.
        sys.stdout, sys.stderr = ekran, hata


def kaynak_wav(x, gercek_zamanli=True):
    t0 = time.perf_counter()
    for i, bas in enumerate(range(0, len(x) - P + 1, P)):
        if gercek_zamanli:  # mikrofon gibi: her pencere ancak 0,5 s dolunca gelir
            bekle = t0 + (i + 1) * P / SR - time.perf_counter()
            if bekle > 0:
                time.sleep(bekle)
        yield x[bas:bas + P]


def kaynak_sounddevice(cihaz, istatistik):
    import sounddevice as sd
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=P, device=cihaz) as akis:
        while True:
            blok, tasma = akis.read(P)
            if tasma:
                istatistik.tasma += 1
                print("\n(uyarı: ses tamponu taştı, pencere kaçırıldı)", flush=True)
            yield blok[:, 0].copy()


def kaynak_arecord(cihaz):
    komut = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(SR), "-c", "1"]
    if cihaz:
        komut += ["-D", str(cihaz)]  # ör. plughw:1,0  (arecord -l ile bakın)
    surec = subprocess.Popen(komut, stdout=subprocess.PIPE)
    try:
        while True:
            ham = surec.stdout.read(P * 2)
            if len(ham) < P * 2:
                raise RuntimeError("arecord akışı kesildi (cihaz doğru mu? arecord -l)")
            yield np.frombuffer(ham, dtype="<i2").astype(np.float32) / 32768.0
    finally:
        surec.terminate()


class Led:
    def __init__(self, ad):
        self.yol = Path("/sys/class/leds") / ad / "brightness" if ad else None
        if self.yol and not self.yol.exists():
            print(f"UYARI: {self.yol} yok, LED kullanılmayacak", flush=True)
            self.yol = None

    def ayarla(self, acik: bool):
        if self.yol:
            try:
                self.yol.write_text("1" if acik else "0")
            except OSError:
                self.yol = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine CPU (karşılaştırma için)")
    ap.add_argument("--cihaz", default=None, help="sounddevice numarası ya da ALSA cihazı (plughw:1,0)")
    ap.add_argument("--wav", type=Path, default=None, help="mikrofon yerine bu dosyayı gerçek zamanlı akıt")
    ap.add_argument("--hizli", action="store_true", help="--wav'ı beklemeden, olabildiğince hızlı işle")
    ap.add_argument("--esik", type=float, default=cikarim.ESIK)
    ap.add_argument("--ortalama-sn", type=float, default=cikarim.ORTALAMA_SN)
    ap.add_argument("--sure", type=float, default=0, help="bu kadar saniye sonra dur (0: sınırsız)")
    ap.add_argument("--kayit", type=Path, default=None, help="olasılıkları yazacak CSV")
    ap.add_argument("--led", default=None, help="alarmda yakılacak /sys/class/leds/<ad>")
    ap.add_argument("--arayuz", action="store_true", help="tam ekran arayüz: kayan spektrogram, olasılık çizgisi, alarm şeridi")
    ap.add_argument("--ortam-ogren", type=float, default=0, metavar="SN",
                    help="ilk SN saniye ortamı dinle (drone yokken) ve eşiği bu ortamın gürültüsüne göre gerekirse yükselt")
    ap.add_argument("--dusuk-seviye", action="store_true", help="deneysel: zayıf sinyale en fazla +20 dB kazanç")
    ap.add_argument("--rapor", type=Path, help="oturum sonunda yazılacak yeni JSON dosyası")
    ap.add_argument("--drone-yok", action="store_true", help="operatör beyanı: oturumda hiç drone yok")
    a = ap.parse_args()
    if not 0 < a.esik < 1 or not math.isfinite(a.ortalama_sn) or a.ortalama_sn <= 0:
        ap.error("Eşik 0 ile 1 arasında, ortalama süresi pozitif olmalı")
    if any(not math.isfinite(sn) or sn < 0 for sn in (a.sure, a.ortam_ogren)):
        ap.error("Süre ve ortam öğrenme süresi negatif olamaz")
    if a.rapor and (a.rapor.exists() or not a.rapor.parent.is_dir()
                    or (a.kayit and a.kayit.resolve() == a.rapor.resolve())):
        ap.error("Rapor için var olan bir klasörde yeni, ayrı bir dosya adı seçin")
    if a.wav and a.kayit and a.kayit.resolve() == a.wav.resolve():
        ap.error("CSV ve giriş WAV dosyası aynı olamaz")
    if a.hizli and a.ortam_ogren:
        ap.error("Ortam öğrenme gerçek zamanlı akış gerektirir")
    ist = Akis()
    oturum = uuid.uuid4().hex

    if a.arayuz:
        panel_gunlugu(a.rapor)
    model = DroneModeli(cpu=a.cpu)
    karar = KararVerici(esik=a.esik, ortalama_sn=a.ortalama_sn)
    led = Led(a.led)
    toplam = None
    if a.wav:
        ses = wav_oku(a.wav)
        toplam = (len(ses) // P) * ozellik.PENCERE_SN
        if not toplam:
            ap.error("En az bir tam ses penceresi gerekli")
        kaynak, kaynak_adi = kaynak_wav(ses, not a.hizli), f"dosya {a.wav.name}"
    else:
        cihaz = int(a.cihaz) if a.cihaz and a.cihaz.isdigit() else a.cihaz
        kaynak = None
        # ALSA adı (ör. plughw:1,0) verilmişse doğrudan arecord. Yoksa önce sounddevice denenir; akış
        # açılıp ilk blok okunana kadar hata çıkabildiği için ilk blok da try içinde alınır.
        if not (isinstance(cihaz, str) and ":" in cihaz):
            try:
                import sounddevice  # noqa: F401
                akis = kaynak_sounddevice(cihaz, ist)
                ilk = next(akis)
                kaynak, kaynak_adi = itertools.chain([ilk], akis), "mikrofon (sounddevice)"
            except Exception as hata:  # noqa: BLE001
                print(f"sounddevice kullanılamadı ({type(hata).__name__}: {hata}); arecord deneniyor", flush=True)
        if kaynak is None:
            if not shutil.which("arecord"):
                sys.exit("Ses kaynağı yok: sounddevice ya da arecord (alsa-utils) gerekli")
            akis = kaynak_arecord(cihaz)
            try:
                ilk = next(akis)
            except RuntimeError as hata:
                sys.exit(f"Mikrofon açılamadı: {hata}")
            kaynak, kaynak_adi = itertools.chain([ilk], akis), f"mikrofon (arecord {a.cihaz or 'varsayılan'})"

    if a.dusuk_seviye:
        kaynak_adi = "KAZANÇ AÇIK · " + kaynak_adi
    csv = open(a.kayit, "w", encoding="utf-8", buffering=1) if a.kayit else None
    if csv:
        csv.write("zaman,olasilik,ortalama,alarm,gecikme_ms,ses_sn,dbfs,sinyal,esik,ogrenme,tasma,oturum,hazir\n")
    if not a.arayuz:
        print(f"KnowlEdge akustik drone tespiti | model: {model.arka_uc} | kaynak: {kaynak_adi}\n"
              f"Karar: son {a.ortalama_sn:g} s ortalaması > {a.esik:g}  ->  ALARM.  Çıkış: Ctrl+C", flush=True)
    ui = None
    ogrenme, ogrenilen = a.ortam_ogren > 0, []
    onceki_tasma = 0
    bitis = "tamamlandi"
    try:
        if a.arayuz:
            from arayuz import Arayuz
            if a.sure:
                sinir = math.ceil(a.sure / ozellik.PENCERE_SN) * ozellik.PENCERE_SN
                toplam = min(toplam, sinir) if toplam else sinir
            ui = Arayuz(model.arka_uc, kaynak_adi, a.esik, karar.n * ozellik.PENCERE_SN, toplam)
        for pencere in kaynak:
            if ist.tasma != onceki_tasma:
                karar.gecmis.clear()
                onceki_tasma = ist.tasma
            db, durum = sinyal_olc(pencere)
            t = time.perf_counter()
            giris = cikarim.sinirli_kazanc(pencere) if a.dusuk_seviye else pencere
            p, mel = model.tahmin(giris)
            ms = (time.perf_counter() - t) * 1000
            ort, alarm = karar.ekle(p)
            if ogrenme:
                alarm = False
                ogrenilen.append(ort)
            degisti = alarm != ist.alarm
            ist.ekle(alarm, ms, durum, ogrenme)
            kalan = (karar.n - len(karar.gecmis)) * ozellik.PENCERE_SN
            if degisti:
                led.ayarla(alarm)
            if csv:
                csv.write(f"{time.time():.2f},{p:.4f},{ort:.4f},{int(alarm)},{ms:.2f},"
                          f"{ist.sure:.1f},{db:.2f},{durum},{karar.esik:.6f},{int(ogrenme)},{ist.tasma},"
                          f"{oturum},{int(not kalan and not ogrenme)}\n")
            if ui:
                ui.ekle(mel, p, ort, ms, db, durum, ist, kalan, ogrenme)
            else:
                if degisti:
                    print(f"\n{KIRMIZI}  DRONE ALGILANDI  {SIFIRLA}" if alarm
                          else f"\n{YESIL}  alarm bitti  {SIFIRLA}", flush=True)
                etiket = "öğrenme" if ogrenme else ("analiz" if kalan else ("ALARM" if alarm else "izleme"))
                print(f"\r{ist.sure:7.1f} s | {etiket:8} | p {p:.2f} | ort {ort:.2f} / {karar.esik:.2f}"
                      f" | {db:6.1f} dBFS {durum:9} | {ms:5.1f} ms  ", end="", flush=True)
            if ogrenme and ist.sure >= a.ortam_ogren:
                ogrenme = False
                karar.esik = max(a.esik, min(0.95, float(np.quantile(ogrenilen, 0.99)) + 0.1))
                karar.gecmis.clear()
                if ui:
                    ui.esik, ui.not_ = karar.esik, f"Ortam öğrenildi · eşik {karar.esik:.2f}"
            if a.sure and ist.sure >= a.sure:
                break
    except KeyboardInterrupt:
        bitis = "kullanici"
    except Exception:
        bitis = "hata"
        raise
    finally:
        led.ayarla(False)
        if csv:
            csv.close()
        if ui:
            ui.kapat(bitis)
        if ist.sayi:
            rapor = ist.rapor(a.drone_yok)
            rapor.update(oturum=oturum, kaynak=kaynak_adi, arka_uc=model.arka_uc, bitis=bitis,
                         esik=karar.esik, ortalama_sn=karar.n * ozellik.PENCERE_SN,
                         dusuk_seviye=a.dusuk_seviye, ortam_ogren_sn=a.ortam_ogren)
            if not ui:
                print(f"\nÖzet: {ist.sayi} pencere ({ist.sure:g} s ses), {ist.alarm_sayisi} alarm, "
                      f"işlem ort. {rapor['islem_ort_ms']:.1f} ms / p95 {rapor['islem_p95_ms']:.1f} ms ({model.arka_uc})")
            if bitis == "hata" or not karar.gecmis or len(karar.gecmis) < karar.n:
                rapor["yanlis_alarm_saat"] = None
            if rapor["yanlis_alarm_saat"] is not None:
                print(f"Drone yok beyanı · {rapor['izleme_sn']:g} s gözlem · "
                      f"{rapor['yanlis_alarm_saat']:g} yanlış alarm/saat (bu oturum)")
            if a.rapor:
                with a.rapor.open("x", encoding="utf-8") as f:
                    json.dump(rapor, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
