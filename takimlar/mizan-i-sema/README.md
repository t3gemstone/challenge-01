# SHS-VisNav — T3-GEM-O1 Üzerinde GNSS Bağımsız Görsel Konumlandırma (Sanal GPS)

T3-GEM-O1 kartının C7x+MMA yapay zekâ hızlandırıcısında çalışan TIDL INT8 XFeat yerel özellik çıkarımı, RANSAC homografi güven kapısı ve 2B Kalman filtresi ile uydu sinyali (GNSS/GPS) olmadan gerçek zamanlı İHA konum kestirimi yapan uçta yapay zekâ sistemidir.

## Problem ve kullanım senaryosu

İnsansız hava araçları (İHA) elektronik karıştırma, sinyal köreltme veya yoğun kapalı alan koşullarında GNSS/GPS konum verisini kaybettiğinde görevini sürdüremez ve güvenli dönüş yapamaz. Bu çalışmada aşağı bakan bir kamera görüntüsü, kart belleğinde çevrimdışı tutulan uydu haritası karolarıyla yerel özellik (keypoint ve 64 boyutlu tanımlayıcı) düzeyinde eşleştirilerek gerçek zamanlı coğrafi konum (enlem ve boylam) üretilmektedir.

Uygulamanın bulut veya yer istasyonu yerine doğrudan T3-GEM-O1 üzerinde (uçta) çalışmasının temel gerekçeleri şunlardır:

- **Bağlantı bağımsızlığı:** GNSS sinyalinin kesildiği ortamlarda veri bağı da kesintili veya gecikmeli olabilir; tüm çıkarım ve eşleştirme internete gereksinim duymadan kart üzerinde yapılır.
- **Düşük gecikme:** T3-GEM-O1'in C7x+MMA hızlandırıcısı ile tek kare özellik çıkarımı 4,73 ms (211,6 FPS) düzeyinde tamamlanır; bu sayede uçuş sırasında gerçek zamanlı konum güncellemesi sağlanır.
- **Düşük güç ve ağırlık bütçesi:** Sabit kanatlı bir İHA gövdesine sığabilecek boyut ve güç tüketimiyle otopilot için yardımcı konum kaynağı oluşturulur.

## Donanım düzeneği

- **Ana işlem kartı:** T3-GEM-O1 (TI AM67A, 4× Cortex-A53 + C7x DSP ve MMA hızlandırıcı, 32 GB eMMC, T3 Gemstone OS Minimal v2026.1)
- **Kamera:** Raspberry Pi Camera Module 3 (Sony IMX708, MIPI CSI0 portu, 15→22 pin kablo, TI VPAC donanım ISP `tiovxisp` + `tiovxmultiscaler` üzerinden 1536×864 @ 60 FPS, aşağı bakar konumda; yedek USB kamera desteği olarak Logitech C920 `libuvc` sürücüsü de mevcuttur)
- **Ataletsel ölçüm ve pusula:** T3-GEM-O1 kart üstü ICM-20948 (9 eksen IMU + AK09916 manyetometre, `/dev/spidev0.3` üzerinden 100 Hz AHRS yönelim okuması)
- **Uçuş platformu ve besleme:** X-UAV Talon (sabit kanat, 4S LiPo batarya, XL4015 DC-DC düşürücü üzerinden 5,20 V ayarlı vidalı klemens beslemesi; tam yük altında 5,06 V → 5,05 V kararlı besleme ölçülmüştür)

![Talon Gerçek Uçuş Harita İzi](docs/talon_ucus_iz.png)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai` 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Değerlendirme betiği yalnızca referans ortamda kurulu gelen `numpy`, `opencv-python` ve TIDL destekli `onnxruntime` kütüphanelerini kullanır; ek `pip` veya `apt` paketi gerektirmez.

```bash
# Referans ortam değişkenlerini yükleme (olcum/calistir.py bunu otomatik yapar)
source /opt/t3-edgeai-env

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı internetsiz çalıştırır)
sudo python3 olcum/calistir.py --takim mizan-i-sema

# Uçuş öncesi 7 adımlı donanım doğrulaması (isteğe bağlı, kart üzerinde)
sudo python3 src/yer_testi.py

# Canlı uçuş kayıt uygulaması (CSI IMX708 + tiovxisp + ICM-20948 + TIDL INT8)
sudo python3 src/ucus_kaydedici.py --saha /home/gemstone/saha_test --model model
```

## Model

- **Mimari:** XFeat (Accelerated Features for Lightweight Image Matching), gri tonlamalı 256×256 giriş, 64 boyutlu yoğun tanımlayıcı haritası (`1×64×32×32`), 65 kanallı anahtar nokta logit haritası (`1×65×32×32`) ve güvenilirlik haritası (`1×1×32×32`)
- **Model biçimi:** ONNX (`model/xfeat_tidl_256.onnx`) ve TI TIDL INT8 derlenmiş hızlandırıcı ikili dosyaları (`model/artifacts_xfeat_int8/`)
- **Model dosyaları:** `model/xfeat_tidl_256.onnx` (2,6 MB) ve `model/artifacts_xfeat_int8/` (2,2 MB) doğrudan repo içindedir (toplam 4,8 MB).
- **Görev türü:** Görsel yerel özellik çıkarımı ve uydu haritası eşleştirmeli coğrafi konum kestirimi (Visual Geo-Localization)
- **Başarım metriği ve gerekçesi:** `kapili_isabet_orani_50m` (RANSAC homografi inlier sayısı ≥ 20 güven kapısını geçen kilitlerin 50 m içinde doğru konumlandırma oranı). Görsel navigasyonda yanlış konum kilidi otopilotun hatalı rotaya sapmasına yol açar; bu nedenle güven kapısı arkasındaki doğruluk (sıfır yanlış kilit) tek başına medyan hatadan daha kritik bir güvenlik ölçütüdür. Ek metriklerde kilit oranı, kapılı medyan hata (m), 25 m isabet oranı ve kapısız hata dağılımı da raporlanmaktadır.
- **Eğitim verisi:** Önceden eğitilmiş XFeat ağırlıkları (MegaDepth + sentetik eşleştirme verisi, Apache-2.0) kullanılmıştır. TIDL INT8 kalibrasyonu için UAV-VisLoc (CC0 1.0) veri setinin 01–06 ve 08–09 numaralı bölgelerinden seçilen görüntüler kullanılmış, test bölgesi kalibrasyon dışında bırakılmıştır.
- **Test verisi:** `test-seti/` klasörü, kalibrasyon ve geliştirme sürecinde hiç kullanılmamış olan UAV-VisLoc Bölge 10 verisinden oluşur: 132 adet 256×256 İHA görüntüsü (`ornekler/`), gerçek enlem-boylam etiketleri (`etiketler.csv`) ve 441 adet 256×256 uydu haritası karosu (`harita/karolar/` ve `harita/karolar.csv`).
- **Eğitim süreci:** Hazır XFeat modeli yeniden eğitilmeden T3-GEM-O1 TIDL kısıtlarına uygun biçimde statik girişli ONNX grafiğine dönüştürülmüş (`training/xfeat_onnx_export.py`) ve INT8 nicemleme kalibrasyonu yapılmıştır (`training/tidl_derle_xfeat.py`).
- **Hızlandırıcıya derleme:** x86_64 Linux (WSL2 Ubuntu 22.04) üzerinde TI `edgeai-tidl-tools` `11_00_06_00` (`SOC=am67a`, `tensor_bits=8`, `accuracy_level=1`) ile `onnx.shape_inference` sonrası statik batch=1 derlemesi yapılmıştır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafiğindeki 58 düğümün 57'si tek bir alt grafik (`subgraph_0`) olarak C7x+MMA hızlandırıcısında INT8 olarak çalışır. Yalnızca çıkış katmanındaki 1 adet `Sigmoid` düğümü (`deny_list:layer_type = Sigmoid`) ile 3×3 NMS, karşılıklı en yakın komşu (MNN) eşleştirme, RANSAC homografi ve 2B Kalman filtresi Cortex-A53 CPU üzerinde çalışır. Uçuş kaydında görüntü ön işleme ve ölçekleme TI VPAC donanım ISP (`tiovxisp` + `tiovxmultiscaler`) üzerinde çalışır.
- **Hazır model kullanıldıysa:** XFeat (`verlab/accelerated_features`, Apache-2.0 lisansı).

## Sonuçlar

T3-GEM-O1 donanımında `olcum/calistir.py --takim mizan-i-sema` (internetsiz, root, TIDL INT8) ile `test-seti/` üzerinde elde edilen sonuçlar ([sonuc_o1_tidl_int8.json](docs/sonuc_o1_tidl_int8.json)):

| Ölçüt | Değer |
|---|---|
| `kapili_isabet_orani_50m` | 1.0000 (%100,0) |
| FPS (NPU çıkarım) | 211.61 |
| Gecikme ortalama / p95 (ms) | 4.73 / 4.85 |
| Kapılı medyan hata (m) | 25.58 |
| Kurulum / toplam değerlendirme süresi (sn) | 0.37 / 235.37 |

Aynı `xfeat_tidl_256.onnx` modeli T3-GEM-O1 üzerinde yalnızca Cortex-A53 CPU (FP32) ile 64,69 ms (15,5 FPS) sürede çalışırken, C7x+MMA TIDL INT8 ile 4,62–4,73 ms (~211–216 FPS) süreye düşerek yaklaşık **14,0× hız kazanımı** sağlamıştır. FP32 ve TIDL INT8 çıkışları arasındaki kosinüs benzerliği tanımlayıcı haritasında `0,9948`, anahtar nokta haritasında `0,9912` olarak ölçülmüştür.

Gerçek X-UAV Talon uçuşunda T3-GEM-O1 + CSI IMX708 (`tiovxisp`) + ICM-20948 donanımıyla 20 dakikalık kesintisiz uçuş kaydı alınmış, pist ve taksi yolu geçişlerinde 60 saniyelik kesitte 19/60 (%31,7) sıfır yanlış kilitli coğrafi konum kilidi elde edilmiştir (`docs/talon_ucus_iz.png`).

## Demo videosu

- **Canlı Demo Videosu (YouTube):** https://youtu.be/0g9PYS78VkI

## Bu yarışmadaki katkı

Proje, Mizan-ı Sema ekibinin otonom İHA görsel navigasyon altyapısının T3-GEM-O1 donanımına taşınması ve uçta hızlandırılması amacıyla bu yarışma kapsamında geliştirilmiştir. Yarışma süresince XFeat modelinin AM67A TIDL 11.00 uyumlu statik ONNX dönüşümü, INT8 kalibrasyonu ve derlenmesi, RANSAC güven kapılı 2-aşamalı harita eşleştirme boru hattı, IMX708 `tiovxisp` + `libuvc` C920 kamera akışı, ICM-20948 C/Python köprüsü, uçuş kayıt/yer testi araçları ve çevrimdışı değerlendirme paketi geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Kod inceleme, hata ayıklama, TIDL derleme betiklerinin hazırlanması ve dokümantasyon düzenlemesinde yapay zekâ kodlama asistanları (Antigravity ve Claude Code) kullanılmıştır; tüm donanım derlemeleri, ölçümler ve gerçek uçuş testleri T3-GEM-O1 kartı ve X-UAV Talon platformu üzerinde ekip tarafından doğrulanmıştır.

## Takım ve lisans

- **Takım:** Mizan-ı Sema (`mizan-i-sema`)
- **Takım Kaptanı:** `@Soirsu`
- **Üyeler:** `@Soirsu`
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** XFeat (`verlab/accelerated_features`, Apache-2.0), UAV-VisLoc veri seti (CC0 1.0), `muozka/gemstone-o1-imx708` (Apache-2.0 / GPL-2.0), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime / TI edgeai-tidl-tools (MIT / BSD-3-Clause), libuvc (BSD-3-Clause).
