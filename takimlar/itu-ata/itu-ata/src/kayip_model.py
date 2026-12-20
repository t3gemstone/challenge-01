"""
Kayip tahmin modeli: ozellik cikarma + risk hesabi.

Ayni kod hem egitimde (egit.py) hem de yer istasyonunda (yer.py) kullanilir,
boylece modelin gordugu ozellikler iki tarafta birebir ayni hesaplanir.
Sadece Python standart kutuphanesi gerekir (numpy / onnxruntime gerekmez).
"""
import json, math, collections

HEDEF_KBPS = [4000, 1500, 600]          # kademe -> hedef bit hizi (hava.py ile ayni)


def gecerli_rssi(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if -120 < x < 0 else None   # -256, 0, nan -> gecersiz


class Ozellik:
    """Her saniye bir olcum alir, son birkac saniyeye bakarak ozellik vektoru uretir."""

    ADLAR = [
        "rssi",            # iki taraftan kotu olani (dBm)
        "rssi_d2",         # son 2 sn'deki degisim
        "rssi_d4",         # son 4 sn'deki degisim
        "rssi_min4",       # son 4 sn'nin en kotusu
        "kayip",           # bu saniyenin kayip yuzdesi
        "kayip_ort3",      # son 3 sn ortalama kayip
        "kayip_var5",      # son 5 sn icinde hic kayip oldu mu (0/1)
        "kopuk",           # bu saniye hic paket gelmedi mi (0/1)
        "jitter",          # ms
        "jitter_ort3",
        "jitter_d2",
        "verim",           # gelen kbps / hedef kbps (WiFi tekrar gonderimleri artinca duser)
        "verim_min3",
        "hedef_mbps",      # su anki kademenin bit hizi
    ]

    def __init__(self):
        self.sifirla()

    def sifirla(self):
        self.rssi = collections.deque(maxlen=5)
        self.kayip = collections.deque(maxlen=5)
        self.jit = collections.deque(maxlen=3)
        self.verim = collections.deque(maxlen=3)
        self.son_rssi = -60.0

    def ekle(self, rssi_yer, rssi_hava, kayip_yuzde, jitter_ms, kbps, kademe, alinan_pkt):
        adaylar = [x for x in (gecerli_rssi(rssi_yer), gecerli_rssi(rssi_hava)) if x is not None]
        if adaylar:
            self.son_rssi = min(adaylar)
        r = self.son_rssi
        self.rssi.append(r)
        kayip_yuzde = min(100.0, max(0.0, float(kayip_yuzde)))
        self.kayip.append(kayip_yuzde)
        j = float(jitter_ms) if jitter_ms == jitter_ms else 0.0
        self.jit.append(j)
        kademe = int(kademe) if kademe == kademe else 0
        hedef = HEDEF_KBPS[max(0, min(kademe, len(HEDEF_KBPS) - 1))]
        self.verim.append(min(1.5, float(kbps) / hedef))

        rl = list(self.rssi)
        kl = list(self.kayip)
        jl = list(self.jit)
        return [
            r,
            r - rl[-3] if len(rl) >= 3 else 0.0,
            r - rl[0] if len(rl) >= 5 else (r - rl[0]),
            min(rl[-4:]),
            kayip_yuzde,
            sum(kl[-3:]) / len(kl[-3:]),
            1.0 if max(kl) > 0.5 else 0.0,
            1.0 if int(alinan_pkt) == 0 else 0.0,
            j,
            sum(jl) / len(jl),
            j - jl[0],
            self.verim[-1],
            min(self.verim),
            hedef / 1000.0,
        ]


class Model:
    """Kucuk sinir agi (MLP) ya da lojistik regresyon; agirliklar JSON dosyasindan."""

    def __init__(self, yol):
        with open(yol) as f:
            m = json.load(f)
        self.ort = m["olcek_ort"]
        self.std = m["olcek_std"]
        self.katmanlar = m["katmanlar"]      # [[W (girdi x cikti), b], ...]
        self.esik = m.get("esik", 0.5)

    def risk(self, x):
        h = [(v - o) / s for v, o, s in zip(x, self.ort, self.std)]
        for i, (W, b) in enumerate(self.katmanlar):
            h = [sum(h[k] * W[k][j] for k in range(len(h))) + b[j] for j in range(len(b))]
            if i < len(self.katmanlar) - 1:
                h = [v if v > 0 else 0.0 for v in h]          # ReLU
        z = max(-30.0, min(30.0, h[0]))
        return 1.0 / (1.0 + math.exp(-z))
