# MechEar

T3 Gemstone O1 üzerinde, tek USB mikrofondan gelen sesi gerçek zamanlı olarak 11 sınıftan birine ayıran, çıkarımı tamamen kartta yapan ses sınıflandırma sistemi.

## Problem ve kullanım senaryosu

Drone, paletli araç ya da robot gibi hareketli platformlar çevrelerindeki sesleri (siren, korna, silah sesi, köpek havlaması, konuşma vb.) kendi gürültüleri altında fark edebilmelidir. MechEar bu sesleri sınıflandırır; konuşmada dili de (Türkçe / İngilizce) ayırt eder.

Neden uçta: platformun sürekli internet bağlantısı olmayabilir, ses akışını buluta göndermek gecikme, bant genişliği ve gizlilik sorunu yaratır. Ses kartta işlenir, dışarı yalnızca sınıf kararı çıkar.

**Bu sürümün kapsamı (dürüst durum):** Teslim edilen sürüm **tek USB mikrofonla canlı ses sınıflandırmasıdır.** Proje belgesinde anlatılan yön bulma (çoklu INMP441 mikrofon dizisi + GCC-PHAT / SRP-PHAT) bu sürümde çalışmaz; mikrofon dizisi için planlanan iştir. Yön bulma kodu (`src/mechear/doa.py`) repoda durur, ancak tek kanalda uygulama yön panelini kendiliğinden kapatır ve bu kod değerlendirmede kullanılmaz.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1
- **Mikrofon:** USB mikrofon (yaka mikrofonu, ALSA adı `UC02`, aygıt `plughw:CARD=UC02,DEV=0`), USB üzerinden. Ses `arecord` ile 44,1 kHz okunur, yazılımda 16 kHz'e indirilir.
- **Ekran:** HDMI ekran; arayüz PySide6 ile kart üzerinde çizilir.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum
# Değerlendirme için ek paket gerekmez: numpy ve onnxruntime referans ortamda hazırdır,
# model dosyası repoda (model/model.onnx, 2,6 MB). requirements.txt ve apt.txt bilerek boştur.
pip install -r requirements.txt
# Yalnızca canlı uygulama için (PySide6, pyyaml, soundfile):
pip install -r src/requirements-app.txt

# Uygulamayı çalıştırma (canlı, USB mikrofon; src/ klasöründen)
cd src
sudo python3 app/main.py --config configs/live_1mic.yaml --source mic --autostart
# Bizim kartımızda bu komut `sudo mechear-run --config configs/live_1mic.yaml --source mic --autostart`
# olarak sarmalanmıştır. HDMI'da masaüstü yoksa başına QT_QPA_PLATFORM=linuxfb ekleyin.

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim mechear
```

`degerlendir.sh`, `src/degerlendir.py`'yi çalıştırır: `test-seti/` içindeki her kaydı canlı uygulamayla aynı çıkarım koduyla (`src/mechear/engine.py`) sınıflandırır ve `$CIKTI_DIZINI` altına `sonuc.json`, `tahminler.csv`, `karisiklik_matrisi.csv` yazar.

## Model

- **Mimari:** MechEarNet: 4 blokluk küçük CNN (her blokta 2× [3×3 Conv + BatchNorm + ReLU] + MaxPool; kanal genişlikleri 24-48-96-192), global ortalama havuzlama, tek tam bağlı katman. Yaklaşık 0,65 M parametre. Giriş: 4 sn ses → 64 mel bantlı log-mel spektrogram, `[1, 1, 64, 397]`. Çıkış: 11 sınıf (`air_conditioner, car_horn, dog_bark, drilling, engine_idling, gun_shot, jackhammer, siren, speech_en, speech_tr, street_music`).
- **Model biçimi:** ONNX (opset 11). BatchNorm katmanları dışa aktarımda Conv'a katlanmıştır; graf yalnızca `Conv, Relu, MaxPool, GlobalAveragePool, Flatten, Gemm` içerir.
- **Model dosyaları:** [`model/model.onnx`](model/model.onnx) ve [`model/model_meta.json`](model/model_meta.json) (sınıf adları, öznitelik ayarları, normalizasyon). Dosya küçük olduğu için repodadır; `indir.txt` gerekmez.
- **Görev türü:** Ses sınıflandırma (tek etiketli, 11 sınıf).
- **Başarım metriği ve gerekçesi:** **Makro F1** (ana metrik), ayrıca doğruluk (accuracy) ve sınıf başına F1. Test setinde sınıflar dengesizdir (konuşma sınıflarında 3, diğerlerinde 21 kayıt). Doğruluk büyük sınıflara ağırlık verir; makro F1 her sınıfı eşit sayar ve hem kaçırılan olayları (recall) hem yanlış alarmları (precision) cezalandırır. Siren ya da silah sesi gibi seyrek ama önemli olayların da iyi tanınması gerektiğinden bu problem için en uygun tek sayı makro F1'dir. Eğitimde model seçimi de doğrulama makro F1'ine göre yapılmıştır.
- **Eğitim verisi:** Herkese açık veri setleri: UrbanSound8K (fold 1–8, `children_playing` hariç 9 sınıf, 6 279 kayıt), ESC-50 (fold 1–3; car_horn, dog, engine, siren), FLEURS (Türkçe ve İngilizce, dil başına 800 kayıt, resmî train bölümü). Platform gürültüsü: DroneAudioSet ve Creative Commons / DVIDS paletli araç kayıtları; eğitimde her örnek -12…+12 dB SNR'de bu gürültülerle anlık karıştırılır. Etiketler kaynak veri setlerinin sınıf etiketlerinden `training/configs/dataset.yaml`'daki eşlemeyle üretilmiştir. Veri seti repoda paylaşılmaz.
- **Test verisi:** `test-seti/`: 195 adet 4 saniyelik, 16 kHz, mono, 16 bit WAV. Biçim, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)'ndeki sınıflandırma biçimidir (ses için tanımlı bir biçim olmadığından görüntü yerine `.wav`): `siniflar.txt` (modelin çıkış sırasıyla sınıf adları) ve `goruntuler/<sinif>/*.wav`; her kaydın kaynağı `kaynaklar.csv`'dedir. Kayıtlar yalnızca eğitim ve doğrulamada **hiç kullanılmamış** test bölümlerinden alınmıştır: UrbanSound8K fold 10, ESC-50 fold 5 ve FLEURS resmî test bölümü. Kayıtlar eğitimdeki gibi hazırlanmıştır (16 kHz'e örnekleme, en yüksek enerjili 4 sn'lik pencere ya da ortalanmış sıfır dolgu). Hazırlayan betik: [`training/build_test_set.py`](training/build_test_set.py).
- **Eğitim süreci:** PC'de PyTorch ile; 40 epoch (epoch başına ~30 sn), AdamW (lr 0,002, weight decay 0,01), batch 128, label smoothing 0,05, sınıf ağırlıkları, SpecAugment, ±6 dB kazanç ve ±0,4 sn kaydırma. Ayarlar `training/configs/train.yaml` ve `training/v2_online_pc/config.yaml`'dadır. Betik sırası: `prepare_dataset.py` → `build_cache.py` → `train.py` → `evaluate.py` → `export_onnx.py` (hepsi `training/` altında).
- **Hızlandırıcıya derleme:** **Henüz yapılmadı.** Model, TIDL'in desteklediği işlemlerle (3×3 Conv, ReLU, MaxPool, GAP, Gemm) bilerek tasarlanmıştır ve ONNX'e opset 11 ile aktarılmıştır. Planlanan adım: TI Edge AI SDK 11.0'ın `edgeai-tidl-tools` araçlarıyla, test bölümünden bir kalibrasyon kümesi kullanarak 8 bit derleme ve `TIDLExecutionProvider` ile çalıştırma. Çıkarım kodu buna hazırdır (`src/mechear/engine.py`, `--provider tidl`): TIDL çalışma zamanı ya da derlenmiş dosyalar yoksa CPU'ya döner ve hangi sağlayıcının kullanıldığını bildirir (`sonuc.json` → `ek_metrikler.tidl_kullanildi`).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Bu sürümde **tamamı CPU'da** (Cortex-A53, ONNX Runtime `CPUExecutionProvider`, 2 iş parçacığı): hem log-mel öznitelik çıkarımı (NumPy) hem CNN. **Hızlandırıcıda çalışan katman yoktur.** Planlanan dağılım: CNN'in tamamı (8 Conv + ReLU, 4 MaxPool, GAP, Gemm) TIDL ile C7x/MMA'da; ses okuma, örnekleme dönüşümü ve log-mel CPU'da.
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan eğitilmiştir.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde (195 kayıt, CPU):

| | O1 (Cortex-A53, CPU) | PC (Apple M2 Pro, CPU, yalnızca karşılaştırma) |
|---|---|---|
| Makro F1 | 0,8755 | 0,8755 |
| Doğruluk | 0,8564 | 0,8564 |
| FPS (4 sn'lik pencere/sn) | 3,21 | 98,2 |
| Gecikme ortalama / p95 (ms) | 311,4 / 333,6 | 10,2 / 10,5 |

O1'de `calistir.py` durumu `basarili`. Doğruluk metrikleri O1 ve PC'de birebir aynıdır (aynı ONNX modeli, aynı NumPy öznitelikleri); yalnızca süreler değişir. O1'de bir kaydın 311 ms'lik gecikmesinin ~47 ms'si log-mel, ~264 ms'si CNN'dir; CNN'in TIDL'e taşınması planlanan hızlanmanın ana kaynağıdır. Canlı uygulama her 0,5 sn'de son 4 sn'yi sınıflandırır, yani gerçek zamanlı çalışmak için 2 FPS yeterlidir.

Daha geniş PC değerlendirmesi (`training/v2_online_pc/`, 10 659 test örneği, platform gürültüsüyle karıştırılmış):

| Koşul | Makro F1 | Doğruluk |
|---|---|---|
| Gürültüsüz | 0,84 | 0,83 |
| Drone gürültüsüyle (-10…+10 dB) | 0,77 | 0,76 |
| Paletli araç gürültüsüyle (-10…+10 dB) | 0,67 | 0,67 |
| Tümü | 0,73 | 0,72 |

Hızlandırıcılı / yalnız CPU karşılaştırması: TIDL derlemesi henüz yapılmadığından yoktur.

## Demo videosu

YouTube bağlantısı: <https://www.youtube.com/shorts/38grgd-8Htc>

Videoda kart, USB mikrofon ve HDMI ekran üzerinde canlı çalışan arayüz görülür; sesler ortamda gerçek zamanlı üretilir, test setindeki kayıtlar kullanılmaz.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): kod incelemesi, hata ayıklama ve teslim dosyalarının (değerlendirme betiği, test seti betiği, README) hazırlanmasında kullanıldı.

## Takım ve lisans

- **Takım:** MechEar
- **Takım Kaptanı:** Muhammed-Ali-Isaoglu
- **Üyeler:** Muhammed-Ali-Isaoglu (kaptan), sametkaya
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Veri setleri: UrbanSound8K (CC BY-NC 3.0), ESC-50 (CC BY-NC 3.0), FLEURS (CC BY 4.0), DroneAudioSet (kaynak sayfasındaki lisans), DVIDS kayıtları (ABD kamu malı) ve Creative Commons lisanslı paletli araç kayıtları. Test setindeki kayıtlar UrbanSound8K, ESC-50 ve FLEURS'tandır; lisansları aynen geçerlidir.
  - Kütüphaneler: ONNX Runtime (MIT), NumPy (BSD-3-Clause), SciPy (BSD-3-Clause), PyTorch (BSD-3-Clause, yalnızca eğitim), ONNX (Apache-2.0), PySide6 / Qt (LGPL-3.0), PyYAML (MIT), python-soundfile (BSD-3-Clause), alsa-utils / arecord (GPL-2.0).
  - Hazır model kullanılmadı.
