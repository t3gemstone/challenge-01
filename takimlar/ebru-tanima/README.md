# Ebru Türü Tanıma: Kamerayla Çevrimdışı Ebru Rehberi

T3 Gemstone O1'e bağlı kamera, önüne tutulan ebrulu kâğıdın türünü (battal, tarak, bülbül yuvası, şal,
çiçekli) kart üzerinde çalışan bir yapay zekâ modeliyle tanır ve ekranda o türün kısa bilgi kartını gösterir.

## Problem ve kullanım senaryosu

Ebru, UNESCO Somut Olmayan Kültürel Miras listesindeki geleneksel bir Türk sanatıdır. Müzede, sahafta ya da bir
atölyede eski bir kitap kapağındaki ebruya bakan biri, onun hangi teknikle yapıldığını çoğu zaman bilemez. Bu proje,
cebe sığan bir "ebru rehberi" yapar: kamerayı kâğıda tutunca tür adı, tekniği ve kısa açıklaması ekrana gelir.

Neden uçta (edge): Müzeler, kütüphane depoları ve atölyeler çoğu zaman internetsizdir; fotoğrafı buluta göndermek
hem gecikme hem de eserlerin görüntüsünü dışarı çıkarma sorunu yaratır. O1 üzerinde çalışan sistem internet,
telefon ya da bilgisayar olmadan, pille çalışan tek bir cihaz olarak kullanılabilir. Bilgi kartları da cihazın
içindedir (`src/bilgi_kartlari.json`).

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S)
- **Kamera:** Waveshare IMX219-77 (Sony IMX219, 8 MP), **MIPI CSI** ile CSI0 konnektörüne,
  `k3-am67a-t3-gem-o1-csi0-imx219.dtbo` overlay'i ile. Görüntü GStreamer hattıyla alınır: `v4l2src → tiovxisp` (donanım ISP'si, Bayer→NV12) `→ tiovxmultiscaler` (640×480) `→ appsink`.
  USB kamera da desteklenir (`--kamera usb`).
- **Ekran:** HDMI monitör (demo) ya da 1,14" Waveshare SPI LCD (ST7789, SPI0 + 2 GPIO).
- **Güç:** USB-C güç kaynağı (pil düzeneği sonraki sürümde).

Düzenek fotoğrafı kamera bağlandıktan sonra `docs/` klasörüne eklenecek.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (repo kök dizininden)
sudo su
source /opt/t3-edgeai-env
pip3 install -r takimlar/ebru-tanima/requirements.txt
# Model ve derlenmiş TIDL dosyaları repoda (model/ebru_nchw.onnx, model/tidl/), indirme gerekmez.
# Kamera: /boot/uEnv.txt overlays= satırına k3-am67a-t3-gem-o1-csi0-imx219.dtbo ekleyip yeniden başlatın, sonra:
/usr/local/bin/gem-camera-setup
/opt/edgeai-gst-apps/scripts/setup_cameras.sh   # setup_cameras.sh: kamerayı ISP için hazırlar

# Uygulamayı çalıştırma (canlı kamera + HDMI ekran)
cd takimlar/ebru-tanima
python3 src/uygulama.py --kamera imx219 --ekran hdmi
# Kamera olmadan tek bir görselle deneme:
python3 src/uygulama.py --resim test-seti/goruntuler/battal/battal_001.jpg

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim ebru-tanima
```

## Model

- **Mimari:** MobileNetV2 (ImageNet ön eğitimli gövde) + Dropout + 5 sınıflı Dense/Softmax, giriş 224×224×3.
  Eğitimde ölçekleme modelin içindeydi; kart modelinde dışarı alındı (aşağıda).
- **Model biçimi:** ONNX (opset 13), Keras'tan `tf2onnx` ile dönüştürüldü. Kartta kullanılan `ebru_nchw.onnx`'te
  giriş kanal-önce (NCHW, 1×3×224×224) ve −1..1 aralığındadır: Keras modelindeki NHWC→NCHW Transpose ve ölçekleme
  (Rescaling) katmanları modelden çıkarılıp ön işlemeye (`src/ebru_model.py`) alındı. Böylece modelde yalnızca
  hızlandırıcının desteklediği katmanlar kaldı. Ön işleme: 256×256'ya boyutlandır, ortadan 224×224 kes, `x/127.5 − 1`.
- **Model dosyaları:** [`model/ebru_nchw.onnx`](model/ebru_nchw.onnx), derlenmiş TIDL dosyaları [`model/tidl/`](model/tidl/),
  sınıf sırası [`model/siniflar.txt`](model/siniflar.txt).
- **Görev türü:** Görüntü sınıflandırma (5 sınıf: battal, bülbül yuvası, çiçekli, şal, tarak).
- **Başarım metriği ve gerekçesi:** **Top-1 doğruluk (accuracy)**. Kullanıcı kameraya bir kâğıt tutar ve tek bir
  cevap görür; bu yüzden "en yüksek olasılıklı tahmin doğru mu?" sorusu doğrudan kullanıcı deneyimini ölçer. Sınıflar
  dengesiz olduğu için (çiçekli ve şal az) `ek_metrikler` içinde sınıf başına F1 ve **makro F1** de raporlanır;
  zayıf sınıflar böylece gizlenmez.
- **Eğitim verisi:** Hazır bir çok sınıflı ebru veri seti bulunamadığı için veri seti bu proje için toplandı ve
  **elle etiketlendi**:
  - Wikimedia Commons "Marbled paper" / "Ebru" kategorileri (`training/ebru_indir.py`): çoğunlukla 16.–19. yüzyıl
    kitap kapağı ve forza kâğıtları; lisanslar Public domain, CC0, CC BY, CC BY-SA (her görselin yazarı ve lisansı
    kaydedildi).
  - The Met Open Access, İslam Sanatı bölümü (`training/met_indir.py`): 28 görsel, CC0.
  - Harvard Art Museums API (`training/harvard_indir.py`): 54 görsel, yalnızca ticari olmayan eğitim amacıyla
    kullanıldı; repoda ve test setinde yoktur.
  - Görseller önce dosya adı/kategoriye göre otomatik ön ayrıldı, sonra `training/etiketle.py` ile tek tek elle
    etiketlendi; ebru olmayan, çok karışık ya da okunamayan 231 görsel atıldı.
  - Son sayılar: tarak 209, battal 175, bülbül yuvası 95, şal 43, çiçekli 24 (toplam 546). Gelgit (8) ve hatip (4)
    çok az olduğu için bu sürüme alınmadı.
  - Verinin niteliği: Görsellerin çoğu müze/kütüphane taraması ya da kitap fotoğrafıdır; Avrupa kitap ciltlerindeki
    "combed" (taraklı) ebrular baskındır. Çağdaş Türk ebrusu, özellikle çiçekli ebru, azdır. Bu, modelin en büyük
    sınırlılığıdır.
  - Zenodo'daki battal ebru parça veri seti (10.5281/zenodo.17547010, CC BY 4.0) indirildi ama v1'de kullanılmadı.
- **Test verisi:** `test-seti/` 78 görsel (battal 24, bülbül yuvası 14, çiçekli 4, şal 6, tarak 30), sınıflandırma
  biçiminde. Eğitim betiği görselleri **kaynağa göre gruplayıp** (aynı kitap, aynı görselin kırpımları aynı grup)
  `StratifiedGroupKFold` ile böldü: %70 eğitim, %15 doğrulama, %15 test. Böylece aynı eserin bir kopyası eğitimde,
  diğeri testte olamaz. Test parçasındaki tek Harvard görseli lisansı nedeniyle çıkarıldı. Kaynak ve lisanslar
  [`test-seti/kaynaklar.csv`](test-seti/kaynaklar.csv)'de.
- **Eğitim süreci:** [`training/egit.py`](training/egit.py), TensorFlow/Keras, CPU, birkaç dakika.
  1) Gövde donuk (freeze), yalnız son katman eğitilir (Adam 1e-3, en çok 20 epok);
  2) gövdenin son 30 katmanı açılıp ince ayar (fine-tuning) yapılır (Adam 1e-5, en çok 15 epok); ikisinde de
  erken durdurma (early stopping). Sınıf dengesizliği için sınıf ağırlıkları (class weights); kameranın kâğıdı farklı
  açı/ışıkta görmesini taklit etmek için veri çoğaltma (augmentation: rastgele kırpma, çevirme, döndürme, yakınlaştırma,
  parlaklık, kontrast). Model sıfırdan değil, ImageNet ağırlıklarından **transfer öğrenme** ile eğitildi.
- **Hızlandırıcıya derleme:** [`training/tidl_derle.py`](training/tidl_derle.py), x86 Ubuntu bilgisayarda TI
  **edgeai-tidl-tools 11_00_08_00** (`SOC=am67a`, `c7x_firmware_version 11_00_00_00`, kartın SDK 11.0 yazılımıyla
  uyumlu) ile `TIDLCompilationProvider` kullanılarak derlendi. **16 bit** nicemleme (quantization) seçildi; 8 bitte
  doğruluk kaybı daha fazlaydı. Kalibrasyon (calibration) için eğitim görselleri kullanıldı, test görselleri değil.
  Çıktı (`artifacts`) `model/tidl/` klasöründedir. `src/ebru_model.py` bu klasörü ve `TIDLExecutionProvider`'ı görünce
  TIDL'i önce **ayrı bir süreçte bir kez dener**; deneme başarılıysa modeli hızlandırıcıda çalıştırır, başarısızsa
  (ya da çökerse) CPU'ya döner. Hangisinin kullanıldığı `sonuc.json`'da `ek_metrikler.tidl_kullanildi` alanında yazar.
- **Kartta TIDL durumu (dürüst not):** İlk derleme kartta `TIDL subgraph Node kernel init failed` hatası verdi
  (derleme aracı ile karttaki C7x yazılımı arasında sürüm uyuşmazlığı). Kartın yazılımına uygun ikinci bir derleme
  yapıldı ve `model/tidl/`'e kondu, ancak teslim anında **kartta henüz denenmedi**. Bu yüzden demo videosu ve aşağıdaki
  kart ölçümü **CPU** ile yapılmıştır. TIDL kartta çalışınca sonuçlar buraya eklenecek.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin **105 düğümünün tamamı** (Conv 52, Clip/ReLU6 35, Add 27,
  Mul 17, Pad 4, GlobalAveragePool, Squeeze, Gemm, Softmax) tek bir TIDL alt grafiğinde (`subgraph_0`) **C7x/MMA
  hızlandırıcısında** çalışacak şekilde derlendi; CPU'ya düşen katman yoktur (`model/tidl/allowedNode.txt`). CPU'da kalanlar:
  kameradan görüntü alma ve Bayer→RGB dönüşümü (GStreamer), ön işleme (boyutlandırma, kırpma, ölçekleme) ve ekrana çizim.
  Derleme bilgisayarında TIDL benzetimiyle (emulation) 79 test görselinde doğruluk CPU'da %78,5, TIDL'de %74,7 çıktı;
  aradaki fark nicemlemeden kaynaklanır ([`training/tidl_dogruluk_pc.py`](training/tidl_dogruluk_pc.py)).
- **Hazır model kullanıldıysa:** MobileNetV2 ImageNet ağırlıkları, Keras Applications (Apache 2.0). Son katmanlar ve
  ince ayar bu proje için eğitildi.

## Sonuçlar

Doğruluk `src/degerlendir.py` ile `test-seti/` üzerinde ölçüldü (CPU, ONNX Runtime). Kart ölçümü T3 Gemstone O1'in
ARM CPU'sunda (TIDL'siz) 10 test görseliyle yapıldı; tüm test setiyle `olcum/calistir.py` sonucu eklenecek.

| | Değer |
|---|---|
| Top-1 doğruluk | 0,782 (78 görsel) |
| Makro F1 | 0,659 |
| Gecikme ortalama (ms, O1 ARM CPU, yalnız model) | 182,6 |
| FPS (O1 ARM CPU) | ~5,5 |
| Gecikme ortalama (ms, x86 bilgisayar CPU, karşılaştırma için) | 3,4 |

TIDL: derleme bilgisayarındaki TIDL benzetiminde (emulation) doğruluk %74,7, CPU'da %78,5 (79 görsellik ilk test
bölmesi). TIDL'in kartta çalışmasıyla gecikmenin belirgin düşmesi beklenir; ölçülünce eklenecek.

Sınıf başına F1: battal 0,92 · tarak 0,82 · bülbül yuvası 0,67 · çiçekli 0,67 · şal 0,22. Şal ebru en çok tarak ile
karışıyor (ikisi de gel-git zemin üzerine yapılır); çiçekli ve şal az veriyle eğitildi. Karışıklık matrisi:
[`training/karisiklik_matrisi.png`](training/karisiklik_matrisi.png).

## Demo videosu

Video bağlantısı kamera ile kartta çekildikten sonra eklenecek. Videoda test setinde olmayan, kameraya canlı tutulan
ebrulu kâğıtlar kullanılacak.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Veri toplama betikleri, elle etiketleme, model eğitimi ve kart uygulaması
yarışma süresinde yapıldı.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): veri indirme ve etiketleme betiklerinin, eğitim betiğinin, kart uygulamasının ve bu README'nin
taslağının yazılmasında ve kavramların öğrenilmesinde kullanıldı. Görsellerin etiketlenmesi elle yapıldı.

## Takım ve lisans

- **Takım:** ebru-tanima
- **Takım Kaptanı:** (GitHub kullanıcı adı eklenecek)
- **Üyeler:** (GitHub kullanıcı adı eklenecek)
- **Danışman:** (var / yok, eklenecek)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - MobileNetV2 ImageNet ağırlıkları: Keras Applications, Apache 2.0
  - TensorFlow / Keras (Apache 2.0), tf2onnx (Apache 2.0), ONNX Runtime (MIT), scikit-learn (BSD-3), Pillow (MIT-CMU), NumPy (BSD-3)
  - Wikimedia Commons görselleri: görsel başına Public domain / CC0 / CC BY / CC BY-SA, ayrıntı `test-seti/kaynaklar.csv`
  - The Met Open Access görselleri: CC0
  - Harvard Art Museums görselleri: yalnızca ticari olmayan eğitim kullanımı; repoda paylaşılmadı
  - Zenodo battal ebru veri seti (10.5281/zenodo.17547010): CC BY 4.0, v1'de kullanılmadı

## Gelecek sürüm fikirleri

- Gelgit ve hatip sınıflarını yeterli veri toplanınca eklemek; "diğer / ebru değil" sınıfı ve serbest girdap
  (Fantasiemarmer).
- **Karma desenler:** Tek bir etiket yerine çok etiketli (multi-label) sınıflandırma ile aynı kâğıtta birden çok tekniği
  tanımak (ör. tarak + sarmal üzerine altın damar).
- Çağdaş Türk ebrusundan, özellikle çiçekli ebrudan, kendi çekilmiş fotoğraflarla veri artırmak; matematiksel ebru
  benzetimiyle (mathematical marbling) sentetik veri üretmek.
- 8 bit nicemlemede doğruluk kaybını azaltmak için nicemlemeye duyarlı eğitim (quantization-aware training).
- Pil, BMS ve SPI ekranla tamamen taşınabilir kutu.
