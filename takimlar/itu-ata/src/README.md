# src/

| Dosya | Görevi |
|---|---|
| `hava.py` | Drone kartı: kamera → ISP → 3 çözünürlük → 3 donanım H.264 kodlayıcı → kademe seçici → UDP/RTP |
| `yer.py` | Yer istasyonu: alım, saniyelik ölçüm, yapay zekâ ile risk tahmini, kademe komutu, kayıt (CSV) |
| `kayip_model.py` | Özellik çıkarma ve model (eğitim ile sahada aynı kod) |
| `veri.py` | Kayıt temizleme, etiket üretme, metrikler |
| `degerlendir.py` | `test-seti/` ile değerlendirme, `sonuc.json` |
| `goruntu.sh` | Canlı görüntüyü kademe/risk yazısıyla açar |
| `kurulum/` | Drone kartında kamera (`kamera-hazirla`) ve video komutlarının kurulumu |
| `sr_izle.py` | Süper çözünürlük (QuickSR x2, C7x/MMA): canlı görüntüyü 480x360 → 960x720 büyütür |
| `sr_goster.sh` | Canlı yan yana gösterim: solda bicubic, sağda yapay zekâ |
| `sr_olc.py` | Süper çözünürlük hız ölçümü: TIDL (C7x/MMA) ve CPU |
| `sr_degerlendir.py` | `test-seti/sr/` üzerinde PSNR (model / bicubic) ve hız |
