#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
etiketle.py - Klavyeyle hızlı görsel etiketleme aracı.

"belirsiz" klasöründeki görselleri tek tek gösterir; bastığın tuşa göre
görseli doğru sınıf klasörüne TAŞIR.

Tuşlar:
    1 battal   2 gelgit   3 tarak   4 şal   5 bülbül yuvası   6 çiçekli   7 hatip
    0 veya Delete : ebru değil / kullanılmaz -> "sil" klasörüne taşı (gerçekten silmez)
    Boşluk        : atla (belirsiz klasöründe kalır, bir dahaki sefere tekrar gösterilmez)
    Z veya Backspace : son işlemi geri al
    Esc veya Q    : çık (istediğin zaman çıkabilirsin, kaldığın yerden devam eder)

Kullanım:
    python etiketle.py                      # ebru_veri\\belirsiz klasörünü etiketle
    python etiketle.py --klasor tarak       # başka bir klasörü kontrol et
    python etiketle.py --atlananlar         # daha önce atladıklarını tekrar göster

Gerekenler: Pillow (Anaconda ile zaten gelir). Yoksa:  python -m pip install pillow
"""

import argparse
import os
import shutil
import sys
import tkinter as tk

try:
    from PIL import Image, ImageTk
except ImportError:
    print("Pillow kütüphanesi bulunamadı. Şu komutu çalıştır, sonra tekrar dene:")
    print("    python -m pip install pillow")
    sys.exit(1)

TUSLAR = {
    "1": "battal", "2": "gelgit", "3": "tarak", "4": "sal",
    "5": "bulbul_yuvasi", "6": "cicekli", "7": "hatip", "0": "sil",
}
GORUNEN = {"battal": "battal", "gelgit": "gelgit", "tarak": "tarak", "sal": "şal",
           "bulbul_yuvasi": "bülbül yuvası", "cicekli": "çiçekli", "hatip": "hatip",
           "sil": "SİL (ebru değil)"}
UZANTILAR = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp")
MAKS_W, MAKS_H = 1000, 700


class Etiketleyici:
    def __init__(self, kok, klasor, atlananlari_goster):
        self.kok = kok
        self.kaynak = os.path.join(kok, klasor)
        self.atla_dosyasi = os.path.join(kok, f"atlananlar_{klasor}.txt")
        self.atlananlar = set()
        if os.path.exists(self.atla_dosyasi) and not atlananlari_goster:
            with open(self.atla_dosyasi, encoding="utf-8") as f:
                self.atlananlar = {s.strip() for s in f if s.strip()}
        for s in list(TUSLAR.values()):
            os.makedirs(os.path.join(kok, s), exist_ok=True)

        self.liste = sorted(d for d in os.listdir(self.kaynak)
                            if d.lower().endswith(UZANTILAR) and d not in self.atlananlar)
        self.toplam = len(self.liste)
        self.yapilan = 0
        self.gecmis = []   # (dosya, nereden, nereye) ; nereye None ise atlandı

        self.pencere = tk.Tk()
        self.pencere.title("Ebru etiketleme")
        self.pencere.configure(bg="#1e1e1e")
        self.ust = tk.Label(self.pencere, font=("Segoe UI", 12), fg="white", bg="#1e1e1e")
        self.ust.pack(pady=(8, 4))
        self.resim = tk.Label(self.pencere, bg="#1e1e1e")
        self.resim.pack(padx=10, pady=4)
        yardim = ("1 battal   2 gelgit   3 tarak   4 şal   5 bülbül yuvası   6 çiçekli   "
                  "7 hatip   |   0/Del sil   Boşluk atla   Z geri al   Esc çık")
        tk.Label(self.pencere, text=yardim, font=("Segoe UI", 11), fg="#9cdcfe",
                 bg="#1e1e1e").pack(pady=(4, 2))
        self.alt = tk.Label(self.pencere, font=("Segoe UI", 11), fg="#b5cea8", bg="#1e1e1e")
        self.alt.pack(pady=(0, 8))
        self.pencere.bind("<Key>", self.tus)
        self.goster()

    def goster(self):
        if not self.liste:
            self.ust.config(text=f"Bitti! {self.yapilan} görsel etiketlendi. Esc ile çık.")
            self.resim.config(image="", text="")
            return
        ad = self.liste[0]
        kalan = len(self.liste)
        self.ust.config(text=f"[{self.toplam - kalan + 1}/{self.toplam}]  {ad}")
        try:
            img = Image.open(os.path.join(self.kaynak, ad))
            img.thumbnail((MAKS_W, MAKS_H))
            self.tkimg = ImageTk.PhotoImage(img.convert("RGB"))
            self.resim.config(image=self.tkimg, text="")
        except Exception as e:
            self.tkimg = None
            self.resim.config(image="", text=f"Görsel açılamadı: {e}\n(0 ile sil klasörüne taşıyabilirsin)",
                              fg="orange", font=("Segoe UI", 12))

    def tus(self, olay):
        k = olay.keysym
        ch = olay.char
        if k in ("Escape",) or ch in ("q", "Q"):
            self.kapat()
            return
        if k == "BackSpace" or ch in ("z", "Z"):
            self.geri_al()
            return
        if not self.liste:
            return
        ad = self.liste[0]
        if k == "Delete":
            ch = "0"
        if ch in TUSLAR and os.path.abspath(os.path.join(self.kok, TUSLAR[ch])) == os.path.abspath(self.kaynak):
            k, ch = "space", ""   # zaten doğru klasörde: onayla, bir daha gösterme
        if ch in TUSLAR:
            hedef = os.path.join(self.kok, TUSLAR[ch])
            yeni_ad = ad
            while os.path.exists(os.path.join(hedef, yeni_ad)):
                kok_ad, uz = os.path.splitext(yeni_ad)
                yeni_ad = kok_ad + "_2" + uz
            shutil.move(os.path.join(self.kaynak, ad), os.path.join(hedef, yeni_ad))
            self.gecmis.append((ad, yeni_ad, TUSLAR[ch]))
            self.liste.pop(0)
            self.yapilan += 1
            self.alt.config(text=f"{ad}  ->  {GORUNEN[TUSLAR[ch]]}")
            self.goster()
        elif k == "space":
            with open(self.atla_dosyasi, "a", encoding="utf-8") as f:
                f.write(ad + "\n")
            self.gecmis.append((ad, ad, None))
            self.liste.pop(0)
            self.alt.config(text=f"{ad}  ->  atlandı")
            self.goster()

    def geri_al(self):
        if not self.gecmis:
            self.alt.config(text="Geri alınacak işlem yok.")
            return
        ad, yeni_ad, sinif = self.gecmis.pop()
        if sinif is None:
            if os.path.exists(self.atla_dosyasi):
                with open(self.atla_dosyasi, encoding="utf-8") as f:
                    satirlar = [s for s in f.read().splitlines() if s.strip()]
                if ad in satirlar:
                    satirlar.reverse()
                    satirlar.remove(ad)
                    satirlar.reverse()
                with open(self.atla_dosyasi, "w", encoding="utf-8") as f:
                    f.write("\n".join(satirlar) + ("\n" if satirlar else ""))
        else:
            shutil.move(os.path.join(self.kok, sinif, yeni_ad), os.path.join(self.kaynak, ad))
            self.yapilan -= 1
        self.liste.insert(0, ad)
        self.alt.config(text=f"Geri alındı: {ad}")
        self.goster()

    def kapat(self):
        print(f"{self.yapilan} görsel etiketlendi, {len(self.liste)} görsel kaldı.")
        self.pencere.destroy()


def main():
    p = argparse.ArgumentParser(description="Klavyeyle ebru görseli etiketleme aracı")
    p.add_argument("--veri", default="ebru_veri", help="veri klasörü (varsayılan: ebru_veri)")
    p.add_argument("--klasor", default="belirsiz", help="etiketlenecek klasör (varsayılan: belirsiz)")
    p.add_argument("--atlananlar", action="store_true", help="atlanan görselleri tekrar göster")
    a = p.parse_args()
    if not os.path.isdir(os.path.join(a.veri, a.klasor)):
        print(f"Klasör bulunamadı: {os.path.join(a.veri, a.klasor)}")
        print("Betiği Ebru_Betik klasörünün içinden çalıştırdığından emin ol.")
        sys.exit(1)
    e = Etiketleyici(a.veri, a.klasor, a.atlananlar)
    e.pencere.mainloop()


if __name__ == "__main__":
    main()
