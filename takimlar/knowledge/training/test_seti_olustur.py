"""Kendi kayıtlarımızdan jüri test setini (test-seti/) üretir. Yalnızca oturumlar.csv'de kullanim=test olan
oturumlar alınır; bu oturumlar hiçbir eğitim/eşik adımında kullanılmaz.

Çıktı:
  test-seti/siniflar.txt                  drone_yok, drone (modelin sınıf sırası)
  test-seti/bilgi.csv                     dosya, sinif, alt_tur, oturum, mesafe_m, ortam, kaynak, sure_sn
  test-seti/ornekler/drone/drone_<oturum>_<no>.wav
  test-seti/ornekler/drone_yok/<alt_tur>_<oturum>_<no>.wav

Kayıtlar örtüşmesiz KLIP_SN'lik kliplere bölünür. Bir alt tür (fan, fon, ...) en fazla --alt-tur-en-fazla
klip verir; fazlası oturumlar arasında eşit dağıtılarak seçilir. Toplam en fazla --en-fazla (şartname: 500).

Kullanım:
  python training/test_seti_olustur.py                 # önizleme (hiçbir şey yazmaz)
  python training/test_seti_olustur.py --yaz           # test-seti/ornekler, bilgi.csv, siniflar.txt yeniden yazılır
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cikarim import wav_oku  # noqa: E402
from kayitlar import POZITIF, kayitlari_listele  # noqa: E402

TEST_SETI = Path(__file__).resolve().parents[1] / "test-seti"
SR = 16000


def wav_yaz(yol: Path, x: np.ndarray) -> None:
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.clip(np.round(x * 32767), -32768, 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klip-sn", type=float, default=10.0)
    ap.add_argument("--alt-tur-en-fazla", type=int, default=40, help="drone dışındaki her alt tür için")
    ap.add_argument("--drone-en-fazla", type=int, default=120)
    ap.add_argument("--en-fazla", type=int, default=500)
    ap.add_argument("--hedef", type=Path, default=TEST_SETI)
    ap.add_argument("--inceleme", type=Path, help="Paket dışında yeni dinleme ve kaynak CSV dosyası")
    ap.add_argument("--yaz", action="store_true")
    a = ap.parse_args()

    kayitlar = [k for k in kayitlari_listele() if k.kullanim == "test"]
    if not kayitlar:
        sys.exit("oturumlar.csv'de kullanim=test olan kayıt yok")
    if a.klip_sn <= 0 or min(a.alt_tur_en_fazla, a.drone_en_fazla, a.en_fazla) <= 0:
        ap.error("Pozitif süre ve kotalar gerekli")
    if a.inceleme and (not a.yaz or a.inceleme.exists() or a.inceleme.resolve().is_relative_to(a.hedef.resolve())):
        ap.error("--inceleme için --yaz ve paket dışında yeni bir CSV yolu gerekli")
    n = max(1, int(a.klip_sn * SR))

    # Sadece konumu tut. Bir NumPy dilimi bile tüm kaynak kaydını bellekte tutar.
    adaylar: dict[str, dict[str, list]] = {}
    gorulen = {}
    for k in kayitlar:
        x = wav_oku(k.yol)
        for bas in range(0, len(x) - n + 1, n):
            parca = x[bas:bas + n]
            if np.abs(parca).max() >= 0.999:  # kırpılmış klip test setine girmesin
                continue
            if np.abs(parca).max() < 1e-3:  # dijital sessizlik (tepe -60 dBFS altı) test klibi olamaz
                continue
            # Aynı PCM iki kez puanlanmasın. İki farklı etiket varsa sessizce seçim yapma.
            kimlik = hashlib.sha256(np.round(parca * 32767).astype("<i2")).digest()
            if kimlik in gorulen:
                onceki = gorulen[kimlik]
                if onceki.sinif != k.sinif:
                    sys.exit(f"Aynı sese farklı etiket: {onceki.yol.name}, {k.yol.name}")
                print(f"Tekrar atlandı: {k.yol.name} ({bas / SR:g} s), ilk kayıt {onceki.yol.name}")
                continue
            gorulen[kimlik] = k
            adaylar.setdefault(k.sinif, {}).setdefault(k.oturum, []).append((k, bas))

    secilen = []
    for alt, oturumlar in sorted(adaylar.items()):
        sinir = a.drone_en_fazla if alt == POZITIF else a.alt_tur_en_fazla
        # oturum kotaları sırayla (round-robin) dağıtılır; her oturumdan klipler kayıt boyunca eşit aralıklı
        # İki düzeyli: önce KAYNAK (oturum adının '-' öncesi: itu, svan, kie, fs, ya da kendi oturumumuz) başına
        # eşit, sonra kaynağın oturumları arasında sırayla. Böylece 36 oturumlu Kielce tek oturumlu ITU'yu ezmez.
        kaynaklar: dict[str, list[str]] = {}
        for o in sorted(oturumlar):
            kaynaklar.setdefault(o.split("-")[0], []).append(o)
        sira = {kk: 0 for kk in kaynaklar}
        kota = {o: 0 for o in oturumlar}
        while sum(kota.values()) < sinir and any(kota[o] < len(v) for o, v in oturumlar.items()):
            for kk, liste in kaynaklar.items():
                if sum(kota.values()) >= sinir:
                    break
                for _ in range(len(liste)):  # bu kaynağın boş olmayan sıradaki oturumu
                    o = liste[sira[kk] % len(liste)]
                    sira[kk] += 1
                    if kota[o] < len(oturumlar[o]):
                        kota[o] += 1
                        break
        for o, v in sorted(oturumlar.items()):
            if kota[o]:
                secilen.extend((alt, *v[i]) for i in np.unique(np.linspace(0, len(v) - 1, kota[o]).round().astype(int)))
    if len(secilen) > a.en_fazla:
        sys.exit(f"{len(secilen)} klip > {a.en_fazla}: --alt-tur-en-fazla / --drone-en-fazla düşürün")

    sayim: dict[str, int] = {}
    for alt, *_ in secilen:
        sayim[alt] = sayim.get(alt, 0) + 1
    n_drone = sayim.get(POZITIF, 0)
    print(f"Toplam {len(secilen)} klip ({a.klip_sn:.0f} s): drone {n_drone}, drone_yok {len(secilen) - n_drone}")
    for alt, c in sorted(sayim.items()):
        oturum_say = len(adaylar[alt])
        print(f"  {alt:<12} {c:4d} klip  ({oturum_say} oturum)")
    boyut = len(secilen) * n * 2 / 1e6
    print(f"Tahmini boyut: {boyut:.0f} MB")
    if n_drone == 0:
        print("UYARI: test setinde drone klibi yok")
    if not a.yaz:
        print("Önizleme. Yazmak için --yaz")
        return

    if not 0 < n_drone < len(secilen):
        sys.exit("İki sınıfta da klip gerekli. Mevcut paket değiştirilmedi.")
    if a.inceleme:
        a.inceleme.parent.mkdir(parents=True, exist_ok=True)
    ornekler = a.hedef / "ornekler"
    if ornekler.exists():
        shutil.rmtree(ornekler)
    satirlar, inceleme = [], []
    sayac: dict[tuple, int] = {}
    onceki_yol = None
    for alt, k, bas in secilen:
        if k.yol != onceki_yol:
            x = wav_oku(k.yol)
            onceki_yol = k.yol
        parca = x[bas:bas + n]
        sinif = POZITIF if alt == POZITIF else "drone_yok"
        anahtar = (alt, k.oturum)
        sayac[anahtar] = sayac.get(anahtar, 0) + 1
        ad = f"{alt}_{k.oturum}_{sayac[anahtar]:03d}.wav"
        hedef = ornekler / sinif / ad
        hedef.parent.mkdir(parents=True, exist_ok=True)
        wav_yaz(hedef, parca)
        if a.inceleme:
            inceleme.append(dict(dosya=f"{sinif}/{ad}", sha256=hashlib.sha256(hedef.read_bytes()).hexdigest(),
                                 kaynak=k.kaynak, alt_tur=alt, kayit=k.yol.name, baslangic_sn=bas / SR,
                                 sure_sn=a.klip_sn, dinlendi="", kanit="", karar=""))
        satirlar.append({"dosya": f"{sinif}/{ad}", "sinif": sinif, "alt_tur": alt, "oturum": k.oturum,
                         "mesafe_m": k.mesafe_m, "ortam": k.ortam, "kaynak": k.kaynak,
                         "sure_sn": a.klip_sn})
    (a.hedef / "siniflar.txt").write_text("drone_yok\ndrone\n", encoding="utf-8")
    with open(a.hedef / "bilgi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)
    if a.inceleme:
        with a.inceleme.open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(inceleme[0]))
            w.writeheader()
            w.writerows(inceleme)
    print(f"Yazıldı: {a.hedef}")


if __name__ == "__main__":
    main()
