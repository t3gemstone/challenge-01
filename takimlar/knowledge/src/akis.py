"""Canlı akışın olay ve sinyal ölçümleri. Ses örneği saklamaz."""
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from ozellik import PENCERE_SN


def sinyal_olc(x):
    db = 20 * np.log10(max(1e-9, float(np.sqrt(np.mean(x ** 2)))))
    if np.max(np.abs(x)) < 1 / 32768:
        durum = "sifir"
    elif np.mean(np.abs(x) >= 0.999) >= 0.001:
        durum = "kirpilma"
    elif db < -55:
        durum = "dusuk"
    else:
        durum = "normal"
    return float(db), durum


def saat(sn):
    dk, sn = divmod(int(sn), 60)
    return f"{dk // 60:02}:{dk % 60:02}:{sn:02}"


@dataclass
class Akis:
    sayi: int = 0
    izlenen: int = 0
    alarm: bool = False
    alarm_sayisi: int = 0
    alarm_pencere: int = 0
    tasma: int = 0
    sinyal: Counter = field(default_factory=Counter)
    son_alarmlar: deque = field(default_factory=lambda: deque(maxlen=5))
    # Kararın değiştiği ses zamanı. Açık alarmın bitişi henüz bilinmez.
    araliklar: list[tuple[float, float | None]] = field(default_factory=list)
    gecikmeler: list = field(default_factory=list)

    @property
    def sure(self):
        return self.sayi * PENCERE_SN

    def ekle(self, alarm, ms, durum, ogrenme=False):
        self.sayi += 1
        self.gecikmeler.append(ms)
        self.sinyal[durum] += 1
        if not ogrenme:
            self.izlenen += 1
        if alarm and not self.alarm:
            self.alarm_sayisi += 1
            self.son_alarmlar.appendleft(self.sure)
            self.araliklar.append((self.sure, None))
        elif self.alarm and not alarm:
            self.araliklar[-1] = (self.araliklar[-1][0], self.sure)
        self.alarm = alarm
        self.alarm_pencere += int(alarm)

    def rapor(self, drone_yok=False):
        """Yalnız operatörün negatif olarak işaretlediği oturumda yanlış alarm/saat hesapla."""
        sn = self.izlenen * PENCERE_SN
        ms = np.array(self.gecikmeler)
        return dict(
            ses_sn=self.sure, izleme_sn=sn, pencere=self.sayi,
            alarm_baslangici=self.alarm_sayisi, alarm_suresi_sn=self.alarm_pencere * PENCERE_SN,
            alarm_araliklari_sn=self.araliklar,
            son_baslangiclar_sn=list(self.son_alarmlar), sinyal_pencere=dict(self.sinyal),
            tampon_tasmasi=self.tasma, islem_ort_ms=round(float(ms.mean()), 3),
            islem_p95_ms=round(float(np.percentile(ms, 95)), 3),
            butce_asimi=int((ms > PENCERE_SN * 1000).sum()),
            drone_yok_beyani=drone_yok,
            yanlis_alarm_saat=round(3600 * self.alarm_sayisi / sn, 4)
            if drone_yok and sn and not self.tasma and not self.sinyal["sifir"] else None,
        )
