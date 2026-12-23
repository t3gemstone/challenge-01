# Eğitim ve veri ayrımı

Komutlar proje klasöründen çalışır. Eğitim ortamı jüri ortamından ayrıdır. Python 3.12, NumPy 2.2.6, SciPy 1.17.0, ONNX 1.17.0 ve OpenCV headless 4.12.0.88 kullanıldı. Kenar modelini üretmek için kamera ve veri indirme gerekmez.

    python -m pip install numpy==2.2.6 scipy==1.17.0 onnx==1.17.0 opencv-python-headless==4.12.0.88
    python training/kenar_egit.py --output yeni-model

Kenar ağının veri ve başlangıç tohumları kodda sabitlenmiştir. Eğitimde 917, doğrulamada 918 ve ağırlık başlangıcında 604 kullanılır. 0,1168 piksel doğrulama MAE değeri 1B kenar profiline aittir. En büyük gradyanı seçen yöntemde 0,3666 pikseldir. CPU ve BLAS sürümü sonuçları etkileyebilir. Süre ölçümünde OPENBLAS_NUM_THREADS=1 ayarlandı. Daha düşük doğrulama hatası veren ağırlıklar saklanır. Ağırlık değişirse son testi tekrar çalıştırın.

Eski maske ağı betiği için ayrıca PyTorch (CPU), ONNX Runtime ve ekipteki GemMetric_Ubuntu_Backup.zip gerekir. Ham eğitim arşivi ve eğitimde kullanılan boş masa fotoğrafı ekipte saklanır. Orijinal eğitim ortamının bire bir yeniden üretimi doğrulanmadı. Mevcut modelle çıkarım için bu işleme gerek yoktur.

    python training/maske.py --archive GemMetric_Ubuntu_Backup.zip --background bos-masa.png --output yeni-maske --epochs 8 --count 1400

maske.py manifestteki dolu maskelerin sınırlarından kesit alır, ölçekler, yansıtır, sentetik veya gerçek arka plan üzerine gölge ve renk farklarıyla yerleştirir. Etiketler ikili maskedir. Eski modelin yeniden eğitimi için yalnızca izinli ekip arşivini kullanın. test-seti/ eğitim ve TIDL kalibrasyonu için kullanılmaz.

## Atölye fotoğraflarıyla maske eğitimi

Bu araçları geliştirme bilgisayarında çalıştırın. Fotoğrafları `fotograflar/train/parca-kodu/` gibi klasörlere ayırın. Bir parçanın bütün çekimleri aynı bölümde olmalı. Sabit kamerayla çekilmiş boş masa fotoğrafı varsa parça klasörüne `background.png` olarak koyun. Boş masa fotoğrafı nesneli çekimle aynı kadrajda ve çözünürlükte olmalı.

    python -m pip install pillow scipy numpy opencv-python
    python training/atolye/import_workshop.py --source fotograflar --root atolye-veri
    python training/atolye/automask.py --root atolye-veri --split train
    python training/atolye/collect.py --root atolye-veri label --split train --proposals

`previews/` maskeyi görüntü üzerinde gösterir. Taslağı açınca nesnenin dış sınırını, deliklerini ve gölgeyi kontrol edin. Hatalı taslağı `R` ile temizleyin veya düzenleyin ve maskeyi `S` ile onaylayın. Araç tek baskın parça için taslak çıkarır. Bağımsız `test/` görüntülerinin etiketlerini elle hazırlayın.

    python training/maske.py --archive GemMetric_Ubuntu_Backup.zip --background bos-masa.png --atolye atolye-veri --output yeni-maske

Bu komut yalnızca `train/` bölümündeki onaylı ve nesne içeren maskeleri mevcut ağın eğitim sahnelerine katar. `egitim.json` kullanılan atölye kesiti sayısını kaydeder. Eğitimde raporlanan IoU sentetik doğrulama sahnelerinden gelir. Fiziksel doğruluğu ayrı parçalar ve bilinen ölçülerle değerlendirin. Karşılaştırma için aday modeli mevcut kenar modeliyle aynı dizine kopyalayın ve `src/degerlendir.py --model` seçeneğiyle çalıştırın.
