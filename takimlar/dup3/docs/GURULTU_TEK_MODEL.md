# Gürültü karışımlı tek model deneyi (14 Aralık)

Amaç: yalnız temiz normal sesle eğitmenin gürültülü/yeni ortamda yanlı kalıp kalmadığını ölçmek ve en dengeli eğitim düzenini seçmek.

Yöntem: yalnız autoencoder (numpy), aynı 136 normal klip (veri_all 76 + telefon 60). Gürültü eğitimde big_70 ve small_60 dosyalarından, **test gürültüsü eğitimde hiç görülmeyen big_80 ve small_75** dosyalarından karıştırıldı (SNR 12/6/0 dB). Her varyant tek eğitim, tek tohum; test setleri: paket (141), veri_all (321), telefon (384). Metrik: klip AUC.

| Eğitim düzeni | paket temiz | paket 12 dB | paket 6 dB | paket 0 dB | veri_all temiz | veri_all 6 dB | telefon temiz | telefon 0 dB |
|---|---|---|---|---|---|---|---|---|
| Sadece temiz | 0.998 | 0.887 | 0.761 | 0.693 | 0.999 | 0.815 | 1.000 | 0.768 |
| Temiz + 12,6 dB | 0.985 | 0.951 | 0.924 | 0.889 | 0.985 | 0.921 | 1.000 | 1.000 |
| Temiz + 20,12,6 dB | 0.963 | 0.937 | 0.913 | 0.895 | 0.961 | 0.912 | 1.000 | 1.000 |
| Temiz + 20,15,10,6,3 dB | 0.972 | 0.947 | 0.922 | 0.907 | 0.973 | 0.922 | 1.000 | 1.000 |
| Temiz + 12 dB | 0.968 | 0.943 | 0.926 | 0.879 | 0.965 | 0.928 | 1.000 | 0.998 |
| Temiz x2 + 12,6 dB | 0.969 | 0.943 | 0.917 | 0.889 | 0.967 | 0.912 | 1.000 | 1.000 |
| Temiz + 15,9 dB | 0.969 | 0.939 | 0.912 | 0.867 | 0.966 | 0.907 | 1.000 | 1.000 |
| Temiz x3 + 12,6 dB | 0.966 | 0.934 | 0.911 | 0.882 | 0.963 | 0.906 | 1.000 | 1.000 |

Bulgular:
- Yalnız temiz eğitim gürültüde belirgin düşüyor (paket, 6 dB: 0,76). Hafif gürültü karışımı bunu 0,91-0,93'e çıkarıyor.
- Bunun bedeli temiz sette yaklaşık 1,3-3 puan (0,998 -> 0,965-0,985).
- Karışımı genişletmek (20..3 dB) ya da temiz ağırlığını artırmak anlamlı kazanç getirmedi; varyantlar arası farklar tek tohum gürültüsü düzeyinde (~0,01-0,02).
- 0 dB (gürültü sinyalle aynı güçte) hiçbir düzende tam çözülmedi (0,87-0,91).
- Telefon mikrofonu setinde tüm düzenler (A hariç 6 dB'de) 1,000.

Sınırlar: yalnız autoencoder ölçüldü (YAMNet-kNN ve birleşik skor ayrı doğrulanmalı); gürültü sentetik karıştırma ve tek bir fabrika gürültüsü kaynağı; tek tohum; gürültü veri setinin lisansı hâlâ teyit edilecek; kartta ölçülmedi.

Öneri: varsayılan modeli 'temiz + 12 ve 6 dB' düzeniyle yeniden eğitmek (birleşik modelde de aynı karışım), kalibrasyonu yerinde yapmak. Karar için tam sistem (AE + YAMNet) testi gerekli.
