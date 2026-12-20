# test-seti/

Eğitimde kullanılmamış 7 kayıt (1877 saniye, 9 kopma başlangıcı). Ayrılan kayıtlar `training/test_kayitlari.txt`'de.

- `girdi/<kayit>.csv`: yer istasyonunun saniyelik ham ölçümü (`yer.py` çıktısı): zaman, etiket, rssi_dbm, hava_rssi_dbm, link_kalite, alinan_pkt, kayip_pkt, kayip_yuzde, jitter_ms, kbps, istenen_kademe, onayli_kademe, tahmin_risk (kayıt anındaki eski formülün değeri; model kullanmaz).
- `hedef/<kayit>.csv`: temizlenmiş her saniye için doğru cevap: zaman, parca, kotu_simdi (bu saniye kayıp > %5), etiket (sonraki 2 sn içinde kayıp > %5).

Kayıtlar yalnızca bağlantı ölçümü içerir; görüntü ya da kişisel veri yoktur.

`sr/sr_kare_XX.npz`: süper çözünürlük testi, drone kameramızdan 25 kare (kişi yüzü ya da kişisel bilgi yok). `yuksek`: 960x720 referans, `dusuk`: 480x360 girdi (bicubic + JPEG kalite 50). `training/sr_test_seti_hazirla.py` üretir.
