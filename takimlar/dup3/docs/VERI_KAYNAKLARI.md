# Veri ve model kaynakları, lisanslar, atıflar

Otoenkoder ve YAMNet-kNN yalnızca NORMAL (sağlam) kayıtlarla eğitildi. Arıza başlığı (v14) normal + arızalı kayıtlarla eğitildi; bu kayıtlar 4. bölümdeki kaynaklardandır. 1. ve 2. kaynakların (test setindeki makineler) arızalı kayıtları yalnızca test setindedir.
Hiçbir ses sentetik değildir; kayıtlar 16 kHz mono'ya çevrilip 10 sn'lik kliplere bölünmüştür (başka işlem yok).

## 1) Brushless DC Motor sound dataset for PdM
- Yazar: Prieto Estacio, R. S. (2023). Mendeley Data, V1. DOI: 10.17632/j4yr5fmhv4.1
- Lisans: CC BY 4.0 (atıf zorunlu, değişiklik yapıldı: yeniden örnekleme/klip)
- Kullanım: sağlam motor kayıtları (M1, M2, M3) eğitim; ayrılmış 6 sağlam + Propeller (M1, M2) + Bearing (M4) arızalı kayıtlar test

## 2) Motor pure sound signal and real industrial environment noise sound signal samples
- Kaynak: Mendeley Data, kayıt kodu 9dpmkgpncw
- Katkıda bulunan: 金, 琳杰 (Mendeley Data kaydı), yayın tarihi 16 Mayıs 2025, sürüm 1, DOI 10.17632/9dpmkgpncw.1
- Lisans: CC BY 4.0 (Mendeley sayfasında doğrulandı, 12 Aralık 2026)
- Kullanılan klasör: "PCB acoustic condenser microphone" (yalnızca ilk 5 dk, 16 kHz mono)
- Sınıflar: n = normal motor (f/l/r = mikrofon konumu ön/sol/sağ);
  b1 = mıknatıs kırığı, b2 = statorda fazla Hall yapıştırıcısı, b3 = yatak motor için fazla sıkı
- Bölme: normal klip 0-19 eğitim, 20-21 atlandı, 22-29 test; arızalı kayıtlar yalnızca test
- Kullanılmayan: "Noise" ve "Smartphone" klasörleri

## 3) Hazır model: YAMNet (Google)
- Lisans: Apache-2.0
- ONNX dosyası: https://huggingface.co/audiomagic/yamnet-onnx  (yamnet.onnx, 16.093.355 bayt)
- SHA256: d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e
- Kullanım: 1024 boyutlu gömme (embedding) + kNN anomali skoru; kendi autoencoder'ımızla birleştirilir (max kuralı)

## Kullanılmayan / uygun olmayan
- YOLOv8: AGPL-3.0, MIT depoyla çakışma riski ve görüntü modeli (biz yalnızca ses kullanıyoruz)
- IDMT-ISA-Electric-Engine: CC BY-NC-ND, test setine konmaz
- MIMII / DCASE: lisansı Zenodo sayfasından doğrulanmadan kullanılmaz

## Yapılacaklar
- [ ] Test setinde kişisel veri olmadığını ve eğitim verisi içermediğini README'de belirt

## 4) Arıza başlığının eğitiminde kullanılan veriler (v14; yalnızca embedding'ler pakette, ses dosyaları yok)
- **Sound database of Industrial Machine for Audio Anomaly Detection (v2)**, Kader B T Shaikh, Naresh P Jawarkar, Vasif Ahmed, Zenodo, 1 Temmuz 2024, DOI 10.5281/zenodo.12685116, lisans CC BY 4.0. Gerçek endüstriyel ortamda hava kompresörü; WAV, 16 kHz mono. Önce yalnızca yeni-makine testinde kullanıldı (docs/KOMPRESOR_DENEYI.md); v14'te normal (60) ve arızalı (230) klipleri arıza başlığının eğitiminde kullanıldı.
- **A Smartphone-Based Acoustic Dataset for Permanent Magnet Debonding Diagnosis in Brushed DC Motor**, Marin Zhilevski, Nikolay Yordanov, Mendeley Data V2, DOI 10.17632/bxcnxfm94c.2, lisans CC BY 4.0 (Mendeley sayfasında doğrulandı). Normal 80, arızalı (mıknatıs ayrılması) 81 klip.
- **Sound Datasets of a Rolling Element Bearing under Various Operating Conditions**, Abdelbaset Ait Ben Ahmed, Mendeley Data, 27 Aralık 2023, DOI 10.17632/n9y9c7xrz3.1, lisans CC BY 4.0 (Mendeley sayfasında doğrulandı). Normal 6, arızalı 32 klip.
- Değişiklikler: 16 kHz mono, 10 sn klipleme, YAMNet embedding çıkarma. Ses dosyaları pakette yok.
