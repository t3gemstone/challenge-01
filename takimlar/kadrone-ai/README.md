# GemMetric · KADRONE_AI · T3 Gemstone O1

GemMetric, sabit kameradan aldığı görüntüyle düz parçaların dış boyutlarını ve görünür deliklerin iç çaplarını milimetre cinsinden ölçer. Atölyede parçaları hızlıca ayırmak ve kumpasla yeniden kontrol edilecek ölçümleri belirlemek için tasarlandı.

**Önceki sürümün çevrimdışı O1 jüri denemesi** · 120 sentetik sahne · 1 mm toleransta **0,9792 ölçüm F1’i** · **0,107 mm dış ölçü MAE** · **4,55 FPS (TIDL)**. [Son kart kontrolü](docs/deney/o1-dogrulama.md)

[Kaynak kodu](src/) · [Modeller](model/) · [Eğitim](training/) · [Test seti](test-seti/) · [HDMI arayüzü](hdmi/) · [Kart kurulumu](docs/O1.md) · [Saha sonuçları](docs/deney/saha/)

![GemMetric ölçüm istasyonu ve O1 kartına bağlı HDMI ekran](docs/duzenek.jpg)

## Problem ve kullanım senaryosu

Kamera sabitken bir A4 kâğıdının dört köşesiyle ölçüm alanını kalibre edin. Kâğıdı kaldırıp boş masayı kaydedin. GemMetric aynı karede birbirine değmeyen kart, disk ve pulları bulur. Yedi kararlı ölçümün ardından dış boyutları ve görünür deliklerin iç çaplarını HDMI ekranda gösterir.

Görüntü işleme, iki modelin çıkarımı ve boyut hesabı O1 üzerinde çevrimdışı çalışır. Kalibrasyon düzleminden yüksekte kalan parçalar, parlama, gölge ve lens bozulması hata yaratabilir. [Ölçüm düzlemi](docs/DUZLEM.md)

## Donanım düzeneği

- **Kart** · T3-GEM-O1.
- **Kamera** · USB üzerinden bağlı UVC kamera. Kartın tanıdığı aygıt adı `UVC Camera (eb1a:2761)` ve USB üretici/ürün kodu `eb1a:2761`. Ticari model doğrulanamadı. Uygulama kamerayı otomatik seçti ve 640 × 480 YUYV görüntü aldı.
- **Ekran ve kontrol** · O1’e doğrudan bağlı HDMI monitör ve USB klavye. Denemede ekran çözünürlüğü 1024 × 768 idi. Kamera görüntüsü, kalibrasyon yönergeleri ve ölçümler HDMI’da gösterilir.
- **Ölçüm alanı** · Kamerayı masaya dik sabitleyin. Mat ve düz bir zemin, dengeli ışık ve baskısız 210 × 297 mm A4 kullanın. Ölçüm boyunca kamera, odak ve çözünürlüğü sabit tutun.

```mermaid
flowchart TD
    cam["USB kamera · 640 × 480"] --> acquire
    keys["USB klavye · Yön tuşları, F7–F9"] --> cal
    subgraph O1["T3 Gemstone O1 · AM67A"]
        acquire["Kare alımı · V4L2"] --> cal["A4 ve boş masa kalibrasyonu"]
        acquire --> prep["Ön işleme · CPU"]
        cal -->|Boş masa| prep
        prep --> mask["Maske ağı · TIDL / C7x · INT8"]
        prep --> contour["Konturlar · CPU"]
        mask --> contour
        contour --> edge["Kenar ağı ve geometrik ölçüm · CPU"]
        cal -->|Pikselden mm’ye dönüşüm| edge
        edge --> stable["7 kararlı ölçüm · CPU"]
    end
    stable --> screen["HDMI monitör · Dış ölçü ve iç çap adayı"]
```

![O1 HDMI çıkışından alınan ölçüm ekranı](docs/deney/saha/01.png)

*İlk oturumdaki ekran kesitinde siyah parçanın çapı 37,58 mm olarak görünüyor. Referans çap 36,71 mm. [Yeni kalibrasyonla tekrar ölçüm](docs/deney/saha/)*

Kart üzerinde işleme sayesinde atölye görüntülerini bir bulut hizmetine göndermeden ve internet bağlantısı olmadan ölçüm yapılabilir.

## Kurulum ve çalıştırma

Yarışmanın referans ortamı eMMC üzerinde T3 Gemstone OS Minimal v2026.1, Ubuntu 22.04 ve `t3-gem-o1-edgeai 11.0`. Jüri testi referans ortamındaki Python, NumPy, OpenCV ve ONNX Runtime paketlerini kullanır. Modeller repodadır. Jüri testi için ek pip/apt bağımlılığı, kamera veya model indirmesi gerekmez. [Kart ortamı ve sorun giderme](docs/O1.md)

**Kurulum.** Depo kökünden `cd takimlar/kadrone-ai` ile takım klasörüne geçin.

**Canlı ölçüm.** V17.1’i denemek için O1’e HDMI monitör, USB kamera ve mümkünse USB fare bağlayın. Kamerayı masaya dik sabitleyin. Masaüstü gerekmez. Proje klasöründe terminalden başlatın.

```bash
sudo bash hdmi/baslat.sh
```

Görüntü O1’in HDMI ekranına gelir. SSH terminali adımları ve kararlı ölçüleri metinle gösterir. Çıkış için Ctrl+C kullanın. Önceden çalışan GemMetric HDMI servisi deneme sırasında durur ve normal çıkışta yeniden başlar. Bu komut kurulu sürümü değiştirmez.

1. **A4.** Boş bir A4’ü yatay yerleştirin. Dört kenarın dışında boşluk bırakın. Kâğıdı sabit tutun. Ekran ikinci adıma geçerse kâğıdı kaldırın. Silik kenarlar için aşağıdaki yöntemi kullanın.
2. **Boş masa.** Kameraya dokunmadan A4’ü, elinizi ve diğer nesneleri kaldırın. Otomatik modda bekleyin. Elle seçim yaptıysanız **Boş masayı kaydet** düğmesine basın.
3. **Ölçüm.** Parçaları önceki A4 alanına birbirine değmeden bırakın. Elinizi çekin. Yedi kararlı ölçümden sonra sağda sonuç görünür. Kamera oynarsa **F9** ile yeniden başlayın.

**V17.1 kamera seçimi**

Kart açıldığında ve normal terminal başlatmasında ilk ekran kamera listesidir. Tek kamera bağlıysa da seçim beklenir. Kamera yoksa bağlayın. Liste iki saniyede bir yenilenir. Önce USB veya V4L2 satırını seçin. Oklar ve Enter ya da fareyle seçimden sonra model yüklenir ve A4 adımı başlar. Açık kaynak belirten komutlar menüyü atlar.

Otomatik açılış için terminal denemesini Ctrl+C ile kapatın. Proje klasöründe bir kez `sudo bash hdmi/kur.sh` çalıştırın. Kurucu varsa eski HDMI hizmetini günceller, etkinleştirir ve hemen başlatır. `bash hdmi/dogrula.sh` ile kurulu kopyayı kontrol edin. SSH oturumunu kapatabilirsiniz. Yerel kontrol için O1’e USB klavye veya fare bağlayın. Otomatik başlatmayı kapatmak için `sudo systemctl disable --now gemmetric-hdmi` kullanın.

| İşlem | Proje klasöründeki komut |
|---|---|
| Uyumlu yerel kameraları listele | `sudo bash hdmi/baslat.sh --liste` |
| Kamera menüsünü aç | `sudo bash hdmi/baslat.sh --sec` |
| Yerel /dev/video2 örneği | `sudo bash hdmi/baslat.sh --kamera 2` |
| Aynı cihaz için GStreamer | `sudo bash hdmi/baslat.sh --gst 2` |
| İsteğe bağlı yerel MJPEG | `sudo bash hdmi/baslat.sh --akis 'http://192.168.1.50:8080/video'` |
| İsteğe bağlı RTSP | `sudo bash hdmi/baslat.sh --akis 'rtsp://192.168.1.50:8554/live'` |
| Yerel test videosu | `sudo bash hdmi/baslat.sh --video "$HOME/deneme.mp4"` |

- Aygıt numarasını listeden alın. Örnek ağ adresini telefon uygulamasının verdiği gerçek akış adresiyle değiştirin. Aynı ağda, yalnız güvendiğiniz kaynakları kullanın. URL içinde kullanıcı adı ve şifre kabul edilmez. Ağ kaynakları otomatik aranmaz. Telefon USB webcam (UVC) modunu destekliyorsa doğrudan O1’e bağlanabilir.
- Yarışmanın çevrimdışı gösteriminde fiziksel kamera kullanın. Ağ ve kayıt girişi isteğe bağlı deneme içindir. Kayıtta önce sabit boş A4, sonra boş masa, ardından nesneler birkaç saniye görünmelidir. Kayıt bittiğinde ölçüm durur. Bu seçenekler resmî test betiğini değiştirmez.
- UVC ve yapılandırılmış V4L2 görüntü aygıtları desteklenir. CSI sensörünün sürücü ve gerekiyorsa ISP ayarları önceden yapılmış olmalıdır. Ham Bayer, eksik overlay ve sensöre özgü ISP ayarları otomatik yapılandırılmaz. Yalnız Wave5 görülüyorsa kamera algılanmamıştır. V4L2 taraması için v4l2-ctl kullanılır. Araç yoksa yalnız UVC birincil düğümleri denenir.
- GStreamer seçeneği v4l2src, gerekirse jpegdec, videoconvert ve appsink kullanır. TI ISP eklentilerini çağırmaz. Ağ ve dosya girişi sistem OpenCV paketinin FFmpeg desteğine ve uygun kodeklere bağlıdır. O1 üzerinde yeni girişleri fiziksel olarak doğrulayın.
- V4L2 yolunda ilan edilen 1280 × 960 sınırını aşmayan en yüksek piksel sayılı ayrık çözünürlük istenir. Sürücü başka boyut verebilir. Büyük kareler en-boy oranı korunarak küçültülür. Terminalde işlenen boyutu kontrol edin. Gerçek hız ve hassasiyet sensöre ve aydınlatmaya bağlıdır.

**Beyaz zeminde elle seçim**

1. A4 ekrandayken **Enter** veya **F5** ile elle seçime geçin. Görüntü donar, kontrast otomatik artar. F6 ile normal görüntüye dönüp tekrar kontrast açabilirsiniz. Noktalar korunur.
2. Sağdaki 4× büyüteci izleyin. **Oklarla** konumu düzeltip **Enter** ile işaretleyin. İmleç sırayla sol üst, sağ üst, sağ alt, sol alt köşelere gider. Kâğıt bulunamadığında imleç yaklaşık başlangıç konumlarına gider. Her noktayı kontrol edin. **Backspace**, F7 veya sağ tık son seçimi geri alır.
3. Dördüncü noktayı Enter ile seçince otomatik hizalama denenir. Çizgileri kontrol edin. F4 öneriyi geri alır veya hizalamayı tekrar dener. Kenar zayıfsa elle seçilen yerler korunur. Fareyle tıklayarak ya da F8 ile seçimde hizalama isteğe bağlıdır. F4 kullanın.
4. **Enter** ile köşeleri onaylayın. Kâğıdı ve ellerinizi kaldırın. **Enter** ile boş masayı kaydedin. Parçayı koyup sabit bırakın.
5. **Tab** sonuç panelinde her parçanın K1, K2… kenarlarını milimetre cinsinden gösterir. Tekrar basarak sonraki sayfaya ve özete geçin. Numaralandırma ilk karede x + y toplamı en küçük köşeden saat yönünde başlar. Numaralar sabit parça boyunca takip edilir. Dar alanlarda sığmayan etiketler için listeyi kullanın. Dairelerde çap gösterilir.

SSH oturumunda ok tuşları, Enter, Backspace ve Tab kullanılabilir. F4–F9 yerine 4–9 rakamlarını kullanın. Küçük wasd ince, büyük WASD hızlı hareket sağlar. F9 otomatik kurulumu baştan alır. Eski bir panel kamerayı açık tutuyorsa ilgili oturumu kapatın. Uygulama kendisi yeniden dener.

Kenar görünümü yalnızca ekrana uygulanır. Hizalama ve ölçüm özgün karelerden hesaplanır. Kamera kâğıtla masa arasında fark kaydetmediyse mat, daha koyu bir altlık kullanın. Altlığı ölçüm boyunca sabit bırakın. Çokgen kenarları görüntüdeki konturun doğrusallaştırılmış bölümleridir. Gölge ve yuvarlatılmış köşeler fazladan kısa kenarlar oluşturabilir.

**Açılışta çalıştırma.** Denemeyi Ctrl+C ile kapattıktan sonra bu sürümün kart açıldığında otomatik çalışmasını istiyorsanız `sudo bash hdmi/kur.sh` ile kurun. Kurulu dosyaları `bash hdmi/dogrula.sh` ile kontrol edin. Depodaki saha ve kart performansı kayıtları önceki sürüme aittir.

## Testleri çalıştırma

**CPU testi.** NumPy, OpenCV ve ONNX Runtime kurulu bir ortamda 120 sentetik sahneyi kameraya ihtiyaç duymadan işleyebilirsiniz.

```bash
GEMMETRIC_CPU_ONLY=1 bash degerlendir.sh
cat yerel-sonuc/sonuc.json
```

**O1 üzerinde jüri testi.** Depo kök dizininde çalıştırın. HDMI servisi çalışıyorsa önce `sudo systemctl stop gemmetric-hdmi` ile hızlandırıcıyı serbest bırakın.

```bash
python3 olcum/kontrol.py --takim kadrone-ai
sudo python3 olcum/calistir.py --takim kadrone-ai
```

Sonuçlar depo kökündeki `sonuclar/` altında tutulur. Canlı ölçüme dönmek için `sudo systemctl start gemmetric-hdmi` kullanın.

## Model

| Model | Giriş ve çıkış | Görev |
| --- | --- | --- |
| [Ön plan CNN’i](model/nesne-maske.onnx) | `1 × 6 × 144 × 192` → tek kanallı ön plan skoru | BGR görüntü ve boş masaya göre ışık farkı düzeltilmiş üç artık kanaldan parça maskesi çıkarır. |
| [Kenar ağı](model/kenar.onnx) | 10 → 32 ReLU → 1 | Kenara dik 11 parlaklık örneğinin 10 farkından piksel altı kenar ofsetini öğrenir. |

İki model ONNX opset 13 ve IR 8 biçimindedir. Klasik konturlar maske tahminini tamamlar. Dikdörtgen köşeleri doğru uydurmayla, disk ve pullar radyal örnekleme ile ölçülür. A4’ün dört köşesinden hesaplanan homografi kamera koordinatlarını masa düzleminde milimetreye dönüştürür.

### Eğitim verisi ve süreç

- **Ön plan ağı.** Önceki ekip prototipindeki sentetik arşivde 1.000 ikili maskeli sahne bulunur. Nesne içeren 937 kaynak kesitin 787’si eğitim, 150’si doğrulama için ayrıldı. Kesitler aydınlatma, gölge, kontrast, boyut ve arka plan değişimleriyle 1.400 eğitim ve 140 doğrulama sahnesine dönüştürüldü. PyTorch ile 8 dönem eğitimde sentetik doğrulama IoU’su 0,8349. İlk eğitim donanımı ve süresi kayıtta yer almıyor. [Eğitim kodu](training/maske.py) · [Eğitim kaydı](model/egitim.json)
- **Kenar ağı.** Yarışma sürümünde sıfırdan eğitildi. Bulanıklık, sensör gürültüsü, eğim ve gölge değişimleri içeren 48.000 analitik profil eğitim, 6.000 ayrı profil doğrulama için üretildi. Etiket gerçek piksel altı geçiş konumudur. NumPy ile CPU’da Adam, 24 dönem, 320 örnekli gruplar kullanıldı. Kayıtlı çalışmada eğitim 0,47 saniye, doğrulama MAE’si 0,1168 piksel. [Eğitim kodu](training/kenar_egit.py) · [Eğitim kaydı](model/kenar.json)
- **Atölye etiketleme.** İsteğe bağlı araçlar fotoğraftan maske taslağı üretir. Eğitim yalnızca elle onaylanan `train/` maskelerini alır. Bu repodaki ağırlıklar atölye fotoğraflarıyla yeniden eğitilmiş bir aday içermez. [Eğitim ve veri ayrımı](training/README.md)

### Test verisi ve başarım metriği

[Test seti](test-seti/README.md), 120 bağımsız sentetik sahne, 4 A4/boş masa referans çifti ve 144 etiketli parça içerir. Set eğitim sahnelerinden ayrı olarak `20261219` tohumu ile üretildi. Girdiler PNG, gerçek nesne türü, konumu ve ölçüler JSON’dur. Değerlendirme kodu gerçek ölçü etiketlerini çıkarım tamamlandıktan sonra okur.

**Birincil metrik ölçüm F1’i @ 1 mm.** Aynı tür ve merkez uzaklığı en fazla 5 mm olan hedef ve tahminler, en yakın çiftlerden başlanarak bire bir eşlenir. Bir eşleşmenin başarılı sayılması için gereken tüm dış boyutlar ve varsa iç çap ayrı ayrı en fazla 1 mm sapmalıdır. Eksik veya fazladan delik başarısız sayılır. F1, başarılı eşleşme sayısının iki katının hedef ve tahmin sayıları toplamına oranıdır. Bu metrik hem kaçan ve fazladan nesneleri hem de ölçüm hatalarını yakalar.

### CPU ve hızlandırıcı

Jüri akışında [ön plan CNN’i](model/nesne-maske-tidl.onnx) AM67A için 8 bit derlenmiştir. Derleyici 23 düğümün tamamını tek C7x alt ağına atadı. Maske ağında CPU’da kalan düğüm yoktur. Kenar ağının tamamı, ön işleme, konturlar ve geometrik ölçüm O1 CPU’sunda çalışır. [Derleme ve kart günlükleri](docs/deney/o1-c7x.txt) · [Doğrulama adımları](docs/O1.md#tidl-doğrulaması)

## Sonuçlar

Resmî `olcum/calistir.py` ile aynı fiziksel O1’de ağ yalıtımı altında 120 sentetik sahne, her yapılandırma için bir koşu. Kartta **Minimal v2026.3**, Ubuntu 22.04.5 ve Edge AI 11.0 kullanıldı. Şartnamedeki Minimal v2026.1 imajında bu sürüm henüz sınanmadı.

| Ölçüm | [CPU](docs/deney/o1-juri-cpu.json) | [TIDL + CPU](docs/deney/o1-juri-tidl.json) |
| --- | ---: | ---: |
| Ölçüm F1’i @ 1 mm | 0,9792 | 0,9792 |
| Toleransı karşılayan parça | 141 / 144 | 141 / 144 |
| Dış ölçü MAE | 0,107 mm | 0,107 mm |
| İç çap MAE · 36 açıklık | 0,048 mm | 0,048 mm |
| İşleme hızı | 3,53 FPS | 4,59 FPS |
| Ortalama gecikme | 283,56 ms | 218,04 ms |
| p95 gecikme | 389,58 ms | 317,87 ms |

Maske ağını C7x’e aktardığımızda F1 aynı kaldı. İşleme hızı %30,0 arttı, ortalama gecikme %23,1 azaldı. MAE değerleri üç ondalığa yuvarlandı. Sentetik sonuçlar fiziksel ölçüm doğruluğunu göstermez.

USB kamera ve klavyeli sürümün [ayrı TIDL kontrolünde](docs/deney/o1-son-kontrol.json) aynı 120 sahnede F1 0,9792, hız 4,55 FPS, ortalama gecikme 219,90 ms ve p95 324,73 ms ölçüldü.

[Canlı O1 günlüğündeki 30 kayıtta](docs/deney/o1-dogrulama.md#usb-kamera-ve-hdmi-hız-kayıtları) USB kamera ve HDMI önizlemenin medyanı 15,8 FPS oldu. Bu değerler görüntü akışına aittir.

[Altı nesnelik saha turunda](docs/deney/saha/#altı-nesnelik-saha-turu) düz oturan ve bağımsız referansı bulunan dört nesnenin yedi boyutunda ortalama mutlak hata **1,40 mm** oldu. Yedi boyuttan ikisi 1 mm toleransını karşıladı. A4 kalibrasyon kontrolü ve tel dahil referansı eksik defter hata hesabına katılmadı.

Süre ölçümü ön işleme, ağ çıkarımı ve geometriyi kapsar. Kamera bekleme, kalibrasyon, dosya okuma ve çizim bu süreye dahil değildir. Fiziksel doğruluk için eğitimde ve testte yer almayan parçalarla [kumpas karşılaştırması](docs/KART-VE-DEMO.md#gerçek-kart-deneyi) uygulanır.

### Açılış ve kaynak kullanımı

O1 açılış günlüğünde kamera ve klavye 20,7 saniyede hazır oldu. A4 bekleme ekranında bir dakika boyunca HDMI sürecinin en yüksek RSS değeri 182,42 MiB, sistem sensörlerinin en yüksek değeri 52,37 °C oldu. [Açılış kaydı ve CPU ölçümü](docs/deney/o1-dogrulama.md#otomatik-açılış-ve-kaynak-kullanımı)

### Bileşenlerin katkısı

Aynı sentetik set üzerinde x86-64 CPU’da yürütülen bu deney, klasik yöntemin ve iki ağın ölçüm doğruluğuna katkısını gösterir.

| Yöntem | F1 @ 1 mm | Dış ölçü MAE |
| --- | ---: | ---: |
| [Klasik görüntü işleme](docs/deney/klasik.json) | 0,7918 | 0,367 mm |
| [Klasik yöntem ve maske ağı](docs/deney/yalniz-maske.json) | 0,8333 | 0,366 mm |
| [İki ağ ve kenar düzeltme](docs/deney/iki.json) | **0,9792** | **0,107 mm** |

Son iki satır arasındaki fark, kenar ağı ve onunla etkinleşen geometrik düzeltmelerin birleşik etkisidir. Üç ölçüm hatası düşük kontrast grubunda görüldü. [Sahne gruplarına göre sonuçlar](docs/deney/gruplar.json)

## Demo videosu

YouTube bağlantı linki: https://youtu.be/3_46FOs6DkI

[HDMI ekran görüntüleri ve saha ölçümleri](docs/deney/saha/) · [Gerçek parça deneyi](docs/KART-VE-DEMO.md)

## Bu yarışmadaki katkı

Önceki A4 ölçüm prototipindeki düzlemsel ölçek ve maske modelinin üzerine iki aşamalı A4/boş masa kalibrasyonu, yarışma için eğitilen piksel altı kenar ağı, iç çap ölçümü ve zaman içinde kararlı ölçüm eklendi. O1’e doğrudan USB kamera akışı, HDMI ekranı ve ayrı bir sentetik jüri setiyle tekrar çalıştırılabilen değerlendirme hazırlandı.

## Kullanılan yapay zekâ araçları

OpenAI ChatGPT ve Codex geliştirmede algoritma taslakları, kod, deney, arayüz, hata analizi ve belgelendirme için kullanıldı. Çıkarım sırasında harici bir yapay zekâ hizmeti çağrılmaz.

## Takım ve lisans

- **Takım** · KADRONE_AI
- **Takım kaptanı** · @TyperG0
- **Üyeler** · @furkk44n-cngizz, @ssRelovess38 ve @LarnexTeam.
- **Danışman** · Yok.
- **Proje lisansı** · [MIT](LICENSE). Ekip, önceki A4 prototipini ve maske ağı ağırlıklarını açık kaynak olarak paylaşma hakkına sahiptir.
- **Modeller ve veri** · Harici hazır model ağırlığı kullanılmadı. Ön plan modeli ekip prototipinden, kenar ağı bu çalışma için eğitilen modelden gelir. Jüri seti ve kenar profilleri proje betikleriyle üretildi.
- **Çıkarım** · [OpenCV](https://opencv.org/license/) Apache-2.0, [NumPy](https://numpy.org/doc/stable/license.html) BSD-3-Clause, [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) MIT. TI Edge AI bileşenleri kartın referans paketinden sağlanır.
- **HDMI** · Sistemin Cairo kitaplığı (LGPL-2.1 veya MPL-1.1) ve DejaVu Sans yazı tipi (Bitstream Vera lisansı ve kamu malı eklemeler) kullanılır. Lisans metinleri kartta `/usr/share/doc/libcairo2/copyright` ve `/usr/share/doc/fonts-dejavu-core/copyright` dosyalarındadır.
- **Eğitim ve veri araçları** · [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) Apache-2.0, [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) BSD-3-Clause, [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) BSD-3-Clause, [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) MIT-CMU.
