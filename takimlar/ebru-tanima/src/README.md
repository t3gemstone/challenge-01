# src/

| Dosya | Ne işe yarar |
|---|---|
| `ebru_model.py` | Ortak kod: ön işleme (256'ya boyutlandır, ortadan 224 kes), NCHW ve −1..1'e çevirme, ONNX Runtime oturumu (önce TIDL `model/tidl/`, olmazsa CPU), tahmin |
| `degerlendir.py` | `test-seti/` üzerinde doğruluk, sınıf başına F1, FPS ve gecikme ölçer, `sonuc.json` yazar |
| `uygulama.py` | Canlı uygulama: IMX219 CSI ya da USB kamera → model → HDMI (masaüstü yoksa /dev/fb0) / SPI ekran / terminal, bilgi kartıyla |
| `ekran_spi.py` | 1,14" Waveshare SPI LCD (ST7789) sürücüsü (henüz kartta denenmedi) |
| `bilgi_kartlari.json` | Her ebru türü için çevrimdışı (offline) bilgi kartı |
| `canli_demo.py` | Kartta denenmiş canlı demo betiği (videoda kullanılan): kamera → model → HDMI/fb0. `--model ../model/ebru_nchw.onnx --siniflar ../model/siniflar.txt --tidl ../model/tidl` ile çalıştırılır |
| `kartta_test.py` | Bir klasördeki görsellerle kartta hızlı test ve süre ölçümü (CPU ya da `--tidl`) |
