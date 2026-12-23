"""HDMI konsolu veya SSH terminali için ANSI gösterge paneli. Ek paket gerektirmez."""
import os
import shutil
import sys

import numpy as np

from akis import saat
from ozellik import PENCERE_SN

ESC = "\033["
SON = ESC + "0m"
PALET = np.array([17, 18, 19, 25, 31, 37, 43, 79, 114, 149, 185, 221, 215, 209, 203])
DURUM = {"normal": "NORMAL", "sifir": "SİNYAL YOK", "dusuk": "SEVİYE DÜŞÜK",
         "kirpilma": "KIRPILMA RİSKİ"}


def ag_durumu():
    """IPv4 varsayılan rota denetimi. Dış bağlantı kurmaz."""
    try:
        with open("/proc/net/route") as f:
            return "var" if any(s.split()[1] == "00000000" for s in f.readlines()[1:] if len(s.split()) > 1) else "yok"
    except OSError:
        return "?"


def renk(kod, yazi):
    return f"{ESC}{kod}m{yazi}{SON}"


# 24 bit ANSI renkleri. Arka planın koyuluğu terminal temasına bağlı kalmaz.
ZEMIN = "48;2;10;21;34"
KART = "48;2;19;37;54"
YAZI = "38;2;231;241;249"
SOLUK = "38;2;163;187;206"
MINT = "38;2;91;233;202"
MAVI = "38;2;112;196;255"
MERCAN = "38;2;255;130;105"
SARI = "38;2;255;210;110"


def zaman(sn):
    return f"{sn:g}".replace(".", ",")


def zaman_cizgisi(akis, genislik, toplam=None):
    """Başlangıç/bitiş kararlarını aynı ses eksenine yerleştir. Kısa olaylar da görünür."""
    son = max(akis.sure, toplam or max(60, 60 * np.ceil(akis.sure / 60)))
    def konum(t):
        return min(genislik - 1, int(t / son * genislik))

    simdi = konum(akis.sure)
    iz = [0] * (simdi + 1) + [-1] * (genislik - simdi - 1)
    for bas, bit in akis.araliklar:
        ilk = konum(bas)
        sinir = min(genislik, int(np.ceil((bit if bit is not None else akis.sure) * genislik / son)))
        for i in range(ilk, max(ilk + 1, sinir)):
            iz[i] = 1
    stiller = {-1: ("38;2;56;78;97", "┄"), 0: (MAVI, "━"), 1: (MERCAN, "█")}
    cizgi = []
    onceki = None
    for i, deger in enumerate(iz):
        stil, isaret = stiller[deger]
        if deger != onceki:
            cizgi.append(ESC + stil + "m")
        cizgi.append("│" if i == simdi and deger == 0 and akis.sure < son else isaret)
        onceki = deger

    etiket = [" "] * genislik
    aralik = max(1, genislik // (len(zaman(son)) + 7))
    adim = next((b * 10**k for k in range(8) for b in (1, 2, 5) if b * 10**k * aralik >= son), son)
    sag = zaman(son) + " sn"
    etiket[-len(sag):] = sag
    for t in np.arange(0, son, adim):
        metin = zaman(t)
        bas = max(0, konum(t) - len(metin) // 2)
        if bas + len(metin) + 2 <= genislik - len(sag):
            etiket[bas:bas + len(metin)] = metin
    return "".join(cizgi), "".join(etiket)


class Arayuz:
    def __init__(self, arka_uc, kaynak, esik, ortalama_sn, toplam=None):
        self.arka_uc, self.kaynak = arka_uc, kaynak
        self.esik, self.ortalama_sn, self.toplam = esik, ortalama_sn, toplam
        self.spek = np.zeros((128, 152), dtype=np.float32)
        self.ort = np.zeros(152)
        self.dolu = 0
        self.ag = ag_durumu()
        self.boy = None
        self.not_ = ""
        self.son = None
        sys.stdout.write(f"{ESC}?25l{ESC}2J")

    def kapat(self, bitis="tamamlandi"):
        try:
            if self.son is not None:
                self._ciz(*self.son, bitis=bitis)
        finally:
            sys.stdout.write(f"{SON}{ESC}?25h\r\n")
            sys.stdout.flush()

    def ekle(self, mel, p, ort, ms, db, durum, akis, kalan, ogrenme):
        self.spek[:, :-4] = self.spek[:, 4:]
        self.spek[:, -4:] = np.stack([b.mean(axis=1) for b in np.array_split(mel, 4, axis=1)], axis=1)
        self.ort[:-4] = self.ort[4:]
        self.ort[-4:] = ort
        self.dolu = min(self.dolu + 4, self.spek.shape[1])
        if akis.sayi % 10 == 0:
            self.ag = ag_durumu()
        self.son = p, ort, ms, db, durum, akis, kalan, ogrenme
        self._ciz(*self.son)

    def _ciz(self, *args, bitis=None):
        try:
            boy = os.get_terminal_size(sys.stdout.fileno())
        except (OSError, AttributeError):
            boy = shutil.get_terminal_size((100, 32))
        bas = (ESC + "2J" if self.boy != boy else "") + ESC + "H"
        self.boy = boy
        g, y = max(1, min(boy.columns - 1, 159)), max(1, boy.lines - 2)
        satirlar = self._panel(g, y, *args, bitis)
        sys.stdout.write(bas + "\r\n".join(satirlar[:y]) + ESC + "J")
        sys.stdout.flush()

    def _panel(self, g, y, p, ort, ms, db, durum, akis, kalan, ogrenme, bitis):
        def satir(metin, stil=YAZI, fon=ZEMIN):
            return renk(f"{fon};{stil}", metin[:g].ljust(g))

        def iki(sol, sag, stil=SOLUK, fon=ZEMIN):
            return satir(sol[:max(0, g-len(sag)-1)].ljust(g-len(sag)) + sag, stil, fon)

        if bitis:
            mesaj = {"tamamlandi": "ANALİZ TAMAMLANDI", "kullanici": "DURDURULDU", "hata": "AKIŞ HATASI"}[bitis]
            vurgu = MAVI if bitis != "hata" else MERCAN
        elif ogrenme:
            mesaj, vurgu = "ORTAM ÖĞRENİLİYOR", SARI
        elif kalan > 0:
            mesaj, vurgu = f"ANALİZ EDİLİYOR   {zaman(kalan)} sn", MAVI
        elif durum == "sifir":
            mesaj, vurgu = "SİNYAL YOK", SARI
        elif akis.alarm:
            mesaj, vurgu = "DRONE ALGILANDI", MERCAN
        else:
            mesaj, vurgu = "DRONE ALGILANMADI", MINT

        sure = saat(akis.sure)
        if self.toplam and g > 72:
            sure += " / " + saat(self.toplam)
        sag = f"{self.arka_uc}   {sure}  "
        ad = "  KnowlEdge   /   Akustik drone tespiti"
        if len(ad) + len(sag) + 1 > g:  # dar terminalde alt başlığı yarıda kesmek yerine hiç yazma
            ad = "  KnowlEdge"
        baslik = iki(ad, sag, "1;"+YAZI, KART)
        kaynak = iki("  " + self.kaynak, f"16 kHz · mono    IPv4 rota {self.ag}  ")
        adet = f"{akis.alarm_sayisi} alarm"
        if bitis and akis.sayi:
            olcum = f"Ort. {np.mean(akis.gecikmeler):.1f} ms   P95 {np.percentile(akis.gecikmeler, 95):.1f} ms"
        else:
            olcum = f"İşlem {ms:.1f} ms"
        serit = iki("  ●  " + mesaj, olcum + "  ", "1;"+vurgu, KART)
        if g < 32:
            return [satir(mesaj, vurgu), satir(adet), satir(sure)]

        # Kayıt ilerledikçe aynı zaman ekseni üzerinde biriken alarm bölgeleri.
        grafik, cetvel = zaman_cizgisi(akis, g-4, self.toplam)
        cizgi = renk(ZEMIN, "  " + grafik + "  ")
        eksen = satir("  " + cetvel, SOLUK)
        araliklar = []
        for bas, bit in reversed(akis.araliklar[-5:]):
            son = zaman(bit) + " sn" if bit is not None else ("kayıt sonu" if bitis else "şimdi")
            parca = zaman(bas) + "–" + son
            if araliklar and len("    ".join(araliklar + [parca])) > g - 5:
                break
            araliklar.append(parca)
        olaylar = satir("  " + ("    ".join(araliklar) or "Henüz alarm yok"), MERCAN if araliklar else SOLUK)
        if g < 64 or y < 15:
            return [satir(mesaj, "1;"+vurgu, KART), iki("  "+adet, saat(akis.sure)+"  "),
                    cizgi, eksen, olaylar, satir(f"  Skor %{ort*100:.1f}   Eşik {self.esik:.2f}"),
                    satir("  "+olcum), satir("  "+self.arka_uc), satir("  "+self.kaynak)]

        s = [baslik, kaynak, serit]
        sol = f"  {self.ortalama_sn:g} sn skor   %{ort*100:4.1f}  "
        sag = f"  Eşik %{self.esik*100:g}  "
        boy = g-len(sol)-len(sag)
        n = round(ort * boy)
        i = min(boy-1, int(self.esik * boy))
        bar = "█" * n + "─" * (boy - n)
        bar = bar[:i] + "│" + bar[i+1:]
        s.append(renk(ZEMIN+";"+YAZI, sol) + renk(ZEMIN+";"+(MERCAN if akis.alarm else MINT), bar[:n])
                 + renk(ZEMIN+";"+SOLUK, bar[n:]+sag))
        s.append(iki(f"  {DURUM[durum]}   {db:.1f} dBFS", f"Anlık %{p*100:.1f}    Taşma {akis.tasma}  ",
                     SOLUK if durum == "normal" else SARI))
        s.append(satir(""))
        s.append(iki("  ALARM ZAMAN ÇİZELGESİ", f"{adet}   ·   {zaman(akis.alarm_pencere*PENCERE_SN)} sn açık  ",
                     "1;"+YAZI, KART))
        s.extend([cizgi, eksen, olaylar])
        s.append(satir(""))
        n = g-8
        h = min(22, y-14)
        if h >= 2:
            s.append(iki("  SPEKTROGRAM   /   Log-Mel", f"Son {min(n, self.dolu)*PENCERE_SN/4:.1f} sn  ", YAZI, KART))
            s.extend(self._spektrogram(n, h))
            s.append(renk(ZEMIN+";"+SOLUK, "  Skor  " + "".join(
                f"{ESC}{MERCAN if v > self.esik else MINT}m" + " ▁▂▃▄▅▆▇█"[round(v*8)] for v in self.ort[-n:])))
        s.append(iki("  " + (self.not_ or f"{akis.sayi} pencere   ·   {zaman(akis.sure)} sn ses"),
                     "Oturum sonu  " if bitis else "Ctrl+C   Durdur  ", SOLUK, KART))
        return s

    def _spektrogram(self, n, h):
        bantlar = np.array_split(self.spek[::-1, -n:], h * 2, axis=0)
        v = np.stack([b.mean(axis=0) for b in bantlar])
        lo, hi = np.percentile(v[:, -self.dolu:], [3, 99.7])
        idx = np.clip((v - lo) / max(float(hi - lo), 0.5), 0, 1)
        palet = PALET[np.rint(idx * (len(PALET)-1)).astype(int)]
        bos = max(0, n - self.dolu)
        for r in range(h):
            etiket = "8 kHz" if r == 0 else ("0 Hz" if r == h - 1 else "")
            satir = [f"{ESC}{ZEMIN};{SOLUK}m{etiket:>6}  ", " " * bos]
            for a, b in zip(palet[2*r, bos:], palet[2*r+1, bos:]):
                satir.append(f"{ESC}38;5;{a};48;5;{b}m▀")
            yield "".join(satir) + SON
