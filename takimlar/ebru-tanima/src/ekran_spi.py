"""
1,14" Waveshare SPI LCD (ST7789, 240x135) sürücüsü. HENÜZ KARTTA DENENMEDİ.

Bağlantı (O1 40 pinli başlık, SPI0 - uEnv.txt'de k3-am67a-t3-gem-o1-spidev0-2cs.dtbo overlay'i):
  VCC->3V3, GND->GND, DIN->MOSI, CLK->SCLK, CS->CE0, DC ve RST -> iki boş GPIO, BL -> 3V3 ya da GPIO
DC/RST için kullanılan GPIO hattı (gpiochip ve hat numarası) aşağıdaki ortam değişkenleriyle verilir:
  EBRU_SPI_AYGIT=/dev/spidev0.0  EBRU_GPIO_CIP=/dev/gpiochip0  EBRU_DC=<hat>  EBRU_RST=<hat>
Gereken Python paketleri: spidev, gpiod (python3-libgpiod), Pillow.
"""
import os, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

G, Y = 240, 135
X_KAYMA, Y_KAYMA = 40, 53   # 1,14" panelin ST7789 belleğindeki konumu (yatay kullanım)


class ST7789:
    def __init__(self):
        import spidev, gpiod
        self.spi = spidev.SpiDev()
        aygit = os.environ.get("EBRU_SPI_AYGIT", "/dev/spidev0.0")
        bus, cs = map(int, aygit.replace("/dev/spidev", "").split("."))
        self.spi.open(bus, cs); self.spi.max_speed_hz = 40_000_000; self.spi.mode = 0
        cip = gpiod.Chip(os.environ.get("EBRU_GPIO_CIP", "/dev/gpiochip0"))
        self.dc = cip.get_line(int(os.environ["EBRU_DC"])); self.dc.request("ebru", gpiod.LINE_REQ_DIR_OUT)
        self.rst = cip.get_line(int(os.environ["EBRU_RST"])); self.rst.request("ebru", gpiod.LINE_REQ_DIR_OUT)
        self.rst.set_value(0); time.sleep(0.05); self.rst.set_value(1); time.sleep(0.15)
        for k, v in [(0x11, None), (0x36, [0x70]), (0x3A, [0x05]), (0x21, None), (0x29, None)]:
            self._komut(k, v); time.sleep(0.12 if k == 0x11 else 0.01)
        try:
            self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
            self.font_k = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        except OSError:
            self.font = self.font_k = ImageFont.load_default()

    def _komut(self, k, veri=None):
        self.dc.set_value(0); self.spi.writebytes([k])
        if veri:
            self.dc.set_value(1); self.spi.writebytes(veri)

    def resim(self, im):
        a = np.asarray(im.convert("RGB").resize((G, Y)), dtype=np.uint16)
        rgb565 = ((a[..., 0] & 0xF8) << 8) | ((a[..., 1] & 0xFC) << 3) | (a[..., 2] >> 3)
        veri = rgb565.byteswap().tobytes()
        x0, y0 = X_KAYMA, Y_KAYMA
        self._komut(0x2A, [x0 >> 8, x0 & 255, (x0 + G - 1) >> 8, (x0 + G - 1) & 255])
        self._komut(0x2B, [y0 >> 8, y0 & 255, (y0 + Y - 1) >> 8, (y0 + Y - 1) & 255])
        self._komut(0x2C); self.dc.set_value(1)
        for i in range(0, len(veri), 4096):
            self.spi.writebytes2(veri[i:i + 4096])

    def kart_goster(self, rgb, baslik, aciklama):
        """Solda kamera görüntüsü küçük, sağda tür adı ve kısa bilgi."""
        im = Image.new("RGB", (G, Y), (0, 0, 0))
        im.paste(Image.fromarray(rgb).resize((96, 72)), (2, 2))
        d = ImageDraw.Draw(im)
        d.text((102, 4), baslik, font=self.font, fill=(255, 220, 120))
        satir, x = "", []
        for kelime in aciklama.split():
            if len(satir) + len(kelime) > 36:
                x.append(satir); satir = ""
            satir += kelime + " "
        x.append(satir)
        for i, s in enumerate(x[:5]):
            d.text((4, 78 + 11 * i), s, font=self.font_k, fill=(255, 255, 255))
        self.resim(im)
