# Tam sistem (autoencoder + YAMNet-kNN) gürültü karışımı testi (14 Aralık)

Yöntem: birleşik model, CPU. Gürültü eğitimde big_70 ve small_60'tan karıştırıldı; **test gürültüsü eğitimde görülmeyen big_80 ve small_75** (12 ve 6 dB). Test: paket test seti (141 klip) ve veri_all (30 normal + rastgele seçilmiş 130 arıza). Eşik: modelin kendi eşiği (birleşik skor 1,0). Doğrulama ayrımı kaynak klip bazında (kopyalar aynı tarafta). Tek tohum.

| Model | Test | AUC | F1 | Normal klibe yanlış alarm oranı |
|---|---|---|---|---|
| Mevcut varsayılan (76 klip, temiz) | paket/temiz | 0.995 | 0.987 | 0.07 |
| Mevcut varsayılan (76 klip, temiz) | paket/gur@12 | 0.894 | 0.928 | 0.53 |
| Mevcut varsayılan (76 klip, temiz) | paket/gur@6 | 0.792 | 0.891 | 0.87 |
| Mevcut varsayılan (76 klip, temiz) | veri_all/temiz | 0.997 | 0.992 | 0.07 |
| Mevcut varsayılan (76 klip, temiz) | veri_all/gur@12 | 0.918 | 0.935 | 0.60 |
| Mevcut varsayılan (76 klip, temiz) | veri_all/gur@6 | 0.834 | 0.912 | 0.83 |
| Yeniden eğitim, yalnız temiz (136 klip) | paket/temiz | 0.999 | 0.974 | 0.20 |
| Yeniden eğitim, yalnız temiz (136 klip) | paket/gur@12 | 0.886 | 0.881 | 1.00 |
| Yeniden eğitim, yalnız temiz (136 klip) | paket/gur@6 | 0.776 | 0.881 | 1.00 |
| Yeniden eğitim, yalnız temiz (136 klip) | veri_all/temiz | 1.000 | 0.977 | 0.20 |
| Yeniden eğitim, yalnız temiz (136 klip) | veri_all/gur@12 | 0.915 | 0.897 | 1.00 |
| Yeniden eğitim, yalnız temiz (136 klip) | veri_all/gur@6 | 0.820 | 0.897 | 1.00 |
| Temiz + 12 ve 6 dB gürültü karışımı (136 klip) | paket/temiz | 0.971 | 0.974 | 0.20 |
| Temiz + 12 ve 6 dB gürültü karışımı (136 klip) | paket/gur@12 | 0.937 | 0.974 | 0.20 |
| Temiz + 12 ve 6 dB gürültü karışımı (136 klip) | paket/gur@6 | 0.917 | 0.974 | 0.20 |
| Temiz + 12 ve 6 dB gürültü karışımı (136 klip) | veri_all/temiz | 0.972 | 0.977 | 0.20 |
| Temiz + 12 ve 6 dB gürültü karışımı (136 klip) | veri_all/gur@12 | 0.934 | 0.977 | 0.20 |
| Temiz + 12 ve 6 dB gürültü karışımı (136 klip) | veri_all/gur@6 | 0.911 | 0.977 | 0.20 |

Bulgular:
- Yalnız temiz eğitilmiş modeller gürültüde normal klipleri alarm sayıyor: 6 dB'de yanlış alarm oranı 0,87-1,00. AUC düşüşünden daha önemli olan bu; eşik gürültülü ortamda işe yaramıyor.
- Gürültü karışımlı model aynı koşullarda yanlış alarm oranını temiz seviyesinde (0,20) tutuyor, AUC 6 dB'de 0,91-0,92 (yalnız temizde 0,78-0,83).
- Bedeli temiz testte AUC ~0,998 -> ~0,971 (yaklaşık 2,7 puan).
- Yanlış alarm oranı 0,20 küçük doğrulama kümesinden (27 temiz klip) gelen eşik belirsizliği; kalibrasyonla düzelir.

Sınırlar: tek gürültü kaynağı ailesi (fabrika motoru gürültüsü), sentetik karıştırma, tek tohum, CPU (kartta ve INT8'de ölçülmedi), gürültü veri seti lisansı teyit edilecek.

## Son model adayı (model_yeni, model_yeni_int8)
Eğitim: 136 normal klip (veri_all 76 + telefon 60) + her birinin 12 ve 6 dB gürültülü kopyası; gürültü 4 dosyanın hepsi (big_70/80, small_60/75), doğrulama kaynak klip bazında. Komut: `python3 training/egit_gurultulu.py --normal-klasor <klasörler> --gurultu-klasor <gürültü> --snr 12 6 --yamnet-onnx model/emb/yamnet.onnx --cikti model_yeni --batch-onnx 32`.
Jüri yolu, paket test seti (141 klip, CPU): model_yeni AUC 0,9754 / F1 0,9737; model_yeni_int8 aynı. Mevcut varsayılan: model 0,9949 / 0,9865; model_int8 0,9952 / 0,9911.
Bu model 4 gürültü dosyasını da gördüğü için "görülmemiş gürültü" sonucu yoktur; o ölçüm yukarıdaki tabloda 2 gürültüyle eğitilen modelle yapıldı. Kartta (TIDL) ve gerçek mikrofonla ölçülmedi. Varsayılan `model/` değiştirilmedi.

## Görülmemiş gerçek makinelerde karşılaştırma (16 Aralık)
Kalibrasyonsuz, hazır eşiklerle; AUC. Kaynaklar: rulman (Mendeley n9y9c7xrz3, Datasets 2, 5 sn'lik klipler: 6 sağlam, 32 arızalı) ve kompresör (Zenodo 12685116: normal_id_00/02'den 30'ar, 18 arıza dosyasından 4'er klip).
| Test | mevcut varsayılan | model_yeni (gürültü karışımlı) |
|---|---|---|
| Paket test seti (temiz) | 0,995 | 0,975 |
| Sentetik gürültü 6 dB, görülmemiş gürültü | 0,79 | 0,92 |
| Rulman (yeni makine) | 0,979 | 0,922 |
| Kompresör, gerçek fabrika (yeni makine) | 0,91 | 0,30-0,64 |
Kompresörde iki sağlam kayıt dosyası mevcut varsayılanda birbirinden ayırt edilemiyor (AUC 0,49), yani 0,91 gerçek ayrımı gösteriyor. model_yeni'de iki sağlam dosya birbirinden tamamen ayrışıyor (0,00): model bu veride kararsız ve arızaların çoğunu sağlam gibi puanlıyor.
Sonuç: gürültü karışımı sentetik gürültüde kazandırıyor, ama görülmemiş gerçek makinelerde kaybettirdi. model_yeni varsayılan yapılmadı. Sınırlar: sağlam örnek sayısı az (rulman), tek tohum, CPU.
