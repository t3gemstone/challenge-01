# Gürültü ve mikrofon dayanıklılığı deneyi (v9)

Veri: "Motor pure sound signal and real industrial environment noise sound signal samples" (Mendeley Data, aynı yazar/seri; lisansı VERI_KAYNAKLARI.md'de teyit edilecek).
İçerik: aynı motor, iki mikrofon (PCB ve akıllı telefon) ve fabrika gürültüsü (big_70/80, small_60/75).
Hazırlık: 16 kHz mono; normal klip 0-19 eğitim, 22+ test; arızalılar yalnızca test. Eğitime gürültü karıştırılmış kopyalar (SNR 12 ve 6 dB) eklendi; test gürültüsü eğitimde kullanılmayan parçalardan.

AUC / F1 (test setleri):
| model | paket test-seti | PCB temiz | telefon temiz | PCB+gürültü 6 dB | telefon+gürültü 6 dB |
|---|---|---|---|---|---|
| model (varsayılan) | 0.995 / 0.99 | 1.000 / 1.00 | 1.000 / 0.83 | 0.825 / 0.96 | 0.807 / 0.83 |
| model_gurultu | 0.966 / 0.97 | 1.000 / 1.00 | 1.000 / 0.96 | 1.000 / 0.99 | 1.000 / 0.96 |

Sıkı kontrol (eğitimde hiç görülmeyen gürültü dosyaları, SNR 3 dB): varsayılan 0.78 / 0.75, gürültülü eğitimli (yalnız Motor verisiyle) 0.999 / 1.000.

Yorum: gürültü karıştırarak eğitmek gürültülü ve farklı mikrofonlu ortamda büyük kazanç sağlıyor, jüri test setinde küçük kayıp var (diğer veri setinin normal kliplerinde). Varsayılan `model/` korundu; gürültülü/canlı ortam için `--model model_gurultu`.
Sınırlar: gürültü sentetik karıştırma, gerçek ortam değil; kartta ölçülmedi; model_gurultu için INT8 sürümü üretilmedi.
