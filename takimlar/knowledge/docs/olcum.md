# KnowlEdge · O1 ölçüm günlüğü

**17 Aralık 2026, İstanbul** · [Teslim sürümü v3a](#teslim-v3a) için O1'de iki temiz klonda 410 klip ve F1 0,9398. Aşağıdaki eski adaylar geliştirme sırasıyla listelenmiştir. 19 Aralık'taki [yerel kazanç deneyi](saha.md) kart ölçümlerinden ayrıdır.

> İlk fiziksel O1 çalışmasında iletişim kurulamadı. Kartın normal yeniden başlatılmasından sonra iki C7x iletişim kanalı da göründü. TIDL günlüğü 161 düğümün 161'inin tek alt grafikte hızlandırıcıya aktarıldığını gösterdi. İmaj ve önyükleme ayarları değiştirilmedi.

## Deney ortamı

| Bileşen | Gözlem |
|---|---|
| Donanım | Gemstone O1, AM67A / J722S |
| İşletim sistemi | Minimal v2026.3 (ekip beyanı), Ubuntu 22.04.5, Linux 6.12.24-ti |
| Referans farkı | Yarışma deposunda Minimal v2026.1 belirtiliyor. Bu koşu yalnız mevcut imajda doğrulandı. |
| Yazılım | t3-gem-o1-edgeai 11.0-3, SDK 11_00_00, ONNX Runtime 1.15.0, NumPy 1.26.4 |
| ONNX SHA-256 | `6636f348d9fc7034ae3f6cd8f4241f73077b46f495090d64914975ef11ef94c3` |
| Ağ BIN SHA-256 | `283c5dc81d1a30edb979feecb2549c3359459da8f3f345039478c0c0840118b3` |
| Saat | Kart internetsiz açılınca ekim tarihi gösterdi. Deney tarihi bilgisayar saatinden alındı. |
| Ses girişi | WAV dosyası. USB mikrofon denenmedi. |

## Aynı modelde hız karşılaştırması

`src/hiz_olcum.py`, sentetik girdiler, 10 ısınma ve 300 ölçüm. Log-mel dönüşümü ortalama 9,98 ms. CPU payı, 500 ms aralık başına süreç CPU süresinin oranıdır.

| Arka uç | Model ort. | Model p95 | Log-mel dahil ort. | CPU payı |
|---|---:|---:|---:|---:|
| CPU, 1 iş parçacığı | 81,70 ms | 83,02 ms | 91,68 ms | %18,3 |
| CPU, 4 iş parçacığı | 50,58 ms | 50,97 ms | 60,56 ms | %42,1 |
| TIDL | 20,07 ms | 20,30 ms | 30,05 ms | %2,2 |

Dört iş parçacıklı CPU'ya göre model süresinde **2,52 kat**, log-mel dahil hesaplamada **2,02 kat** hızlanma gözlendi. 64 sentetik pencerede 0,5 eşiğiyle CPU ve TIDL 63 kez aynı kararı verdi. En büyük olasılık farkı 0,1711. Bu deney, derleme raporundaki örneklerden ayrıdır.

## İnternetsiz jüri provası

`olcum/kontrol.py` ve `olcum/calistir.py` ayrı bir çalışma kopyasında çalıştı. Yalnız ITU ARIS doğrulama bölümünden 29 pozitif ve 6 negatif klip, toplam 700 pencere kullanıldı. Bu kayıtlar kalibrasyon içindir. Jüri test paketine taşınmayacaktır.

| Koşu | Ortalama | p95 | Pencere/s | Sonuç |
|---|---:|---:|---:|---|
| TIDL 1 | 30,836 ms | 31,139 ms | 32,43 | Başarılı |
| TIDL 2 | 30,918 ms | 31,631 ms | 32,34 | Başarılı |
| CPU, 2 iş parçacığı | 69,950 ms | 72,345 ms | 14,30 | Başarılı |

Her iki TIDL koşusu ve CPU aynı 35 klip kararını verdi. İlk alarm ortancası 2,0 saniye. 30,836 ms, bir pencere işleme süresidir. Negatif örnekler altı kliple sınırlı olduğu için saha yanlış alarm sıklığı hakkında çıkarım yapılamaz.

## Kesintisiz WAV akışı

Aynı 35 kalibrasyon klibi sabit sırayla tekrar edilerek 90 adet 10 saniyelik bölüm halinde oynatıldı. `dinle.py` gerçek zamanlı akışta 15 dakikada 1.800 satır yazdı. İlk ve son pencere arasında 899,5 saniye geçti. Günlükte ortalama 30,96 ms, p95 31,11 ms ve en yüksek 32,86 ms ölçüldü. 500 ms üzerinde işlem yoktu. Bu deneme mikrofon sürücüsünü veya yeni kayıt ortamlarını sınamıyor. Terminal arayüzü ayrıca bir WAV ile hata vermeden tamamlandı. HDMI görüntüsü gözle doğrulanmadı.

## İlk iki yerel eğitim deneyi

Bu karşılaştırma aynı 35 kalibrasyon klibinde, aynı kartta CPU ile, 2 saniye ve 0,85 eşik sabit tutularak yapıldı. Yeni modeller yalnız ITU ARIS ile 200 adım eğitildi. Eğitim hacmi ve önceden görülen kaynaklar farklı olduğundan sonuçlardan mimari üstünlük çıkarılamaz.

| Model | Yakalanan / pozitif | Yanlış alarm / negatif | Klip F1 | Ortalama |
|---|---:|---:|---:|---:|
| Depodaki mn10 | 29 / 29 | 0 / 6 | 1,0000 | 69,95 ms |
| ITU mn05 | 20 / 29 | 0 / 6 | 0,8163 | 36,29 ms |
| ITU mn10 | 14 / 29 | 0 / 6 | 0,6512 | 70,13 ms |

Mevcut modeli değiştirmedik. Yeni modeller için kaynaklar arası kalibrasyon denemeleri ayrı yürütülüyor. Eğitim kayıtları, test sesleri ve modelin kullanım izinleri tamamlanana kadar bu sonuçlar teslim başarımı olarak kullanılmamalı.

**Kaynak** · Muhaciroglu ve Akgul, [ITU ARIS Lab. Acoustic Drone Dataset](https://doi.org/10.5281/zenodo.22682339), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Yayıncının ayrık zaman bölümü korundu. Örtüşen parçalar birleştirildi, 16 kHz tek kanala çevrildi ve 10 saniyelik kliplere bölündü.

## Genişletilmiş karşılaştırma · İTÜ ve Flip

Yerel deney için [DJI Flip](https://doi.org/10.5281/zenodo.23613504) ve [ITU ARIS](https://doi.org/10.5281/zenodo.22682339) kaynaklarının eğitim ve kalibrasyon bölümleri kullanıldı. Flip'ten her kayıt için bir kanal seçildi. 1.200 adım, batch 24, 80 ısınma adımı, tohum 42 ve mikrofon artırmasıyla iki doğrudan eğitim koşusu yapıldı. Bu iki deneyde öğretmen kullanılmadı. Ağırlık seçimi yalnız kalibrasyondan yapıldı. Yeni mn05'in 300. ve mn10'un 900. adımları seçildi.

- Eğitimde 26.399 pozitif ve 7.573 negatif yarım saniyelik pencere var.
- Kalibrasyondaki 5.382 pozitif ve 2.561 negatif pencereden kayıt sınırlarını aşmadan 375 tam klip oluşturuldu. 252 pozitif ve 123 negatif klip kaldı. Bunların 340'ı Flip'ten, 35'i İTÜ'den geldi.
- İki modelin veri kimliği `28f5360d2c79bbbb5dad47230dc19bbe1bb7e9f79279afef16ecaf450a4096da`. Yeni adaylar depo modelinden ayrı saklanıyor.

### Aynı ayarlarda bilgisayar CPU karşılaştırması

`training/karsilastir.py` tüm modeller için 2 saniyelik ortalama ve 0,85 eşiği kullandı.

| Model | TP | FN | FP | TN | Klip F1 |
|---|---:|---:|---:|---:|---:|
| Depodaki mn10 | 218 | 34 | 8 | 115 | 0,9121 |
| Yeni mn05 | 89 | 163 | 0 | 123 | 0,5220 |
| Yeni mn10 | 138 | 114 | 0 | 123 | 0,7077 |

İTÜ'deki 35 kaydın tamamını doğru sınıflandıran depo modeli, aynı ayarlarla Flip'te 34 pozitif klibi kaçırdı ve 8 yanlış alarm verdi. İTÜ doğrulaması tek başına yeterli değildi. Bu tablo farklı modellerin aynı eşikteki davranışını gösterir. Her aday için ayrı seçilen ayarlar ayrı tabloda raporlanır.

### Veri kontrolü

Dört kaynakta 487 yerel WAV incelendi. 230 eğitim, 53 kalibrasyon ve 204 test kaydı var. `training/ayrim_kontrol.py` yarım saniye aralıklarla taranan bir saniyelik sessiz olmayan PCM bloklarında gruplar arası birebir eşleşme bulmadı. Bu kontrol yeniden örneklenmiş yakın kopyaları dışlamaz.

İlk test taslağında [Svanström](https://doi.org/10.5281/zenodo.5500576) ortam sesinin bir birebir kopyası ayrıldı. [Surrey](https://doi.org/10.5281/zenodo.6459183) ve Flip eklendiğinde 207 kliplik aday paket teknik kontrolden geçti. Kaynak başına adetler İTÜ 32, Svanström 77, Flip 79 ve Surrey 19. Dinleme, paylaşım izni ve atıf incelemesi tamamlanmadan bu paket teslim edilemez. Ölçüm ve ayar seçimi sırasında paket kapalı tutuldu.

## 17 Aralık gece · İzinli veriyle yeni modeller

Yeni adaylar yalnız ITU ARIS, DJI Flip ve DDL Surrey'in eğitim kayıtlarıyla eğitildi. Konuşma işareti alan kayıtlar çıkarıldı. İkinci adayda MUSAN noise (CC BY 4.0) ve RWTH rüzgâr (MIT) yalnız eğitim negatifi olarak eklendi. Ayrıntılar ve komutlar [eğitim kaydında](../training/README.md). Bütün adaylar EfficientAT mn10'un AudioSet ağırlıklarından başladı. Laptoptaki RTX 3050'de 6.000 adım, batch 128 ve mikrofon artırması kullanıldı.

**Seçim kuralı (`training/kart_esik.py`).** 1–5 saniyelik ortalama ve 0,30–0,95 eşikleri taranır. Yanlış alarm hem toplamda hem kaynak ortalamasında en fazla %1 olmalı. Bu koşulu sağlayanlar arasında kaynak başına ortalama yakalaması en yüksek ayar seçilir. Test paketi bu aşamada açılmadı.

### Kalibrasyon A · 313 klip (262 drone, 51 drone yok)

Yeni izinli paketin kalibrasyon kayıtlarından alınan 10 saniyelik kesitler. Kaynaklar Flip 270, ITU 33 ve Surrey 10. Laptop CPU'sunda ONNX Runtime ile ölçüldü.

| Aday | Veri izni | Ortalama | Eşik | TP | FN | FP | TN | Klip F1 | Kaynak ort. yakalama |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Depodaki mn10 (`d8fb410`) | Belgesiz, DADS ve ESC-50 içerebilir | 2 s | 0,80 | 239 | 23 | 0 | 51 | 0,954 | 0,966 |
| ITU+Flip mn10 (CPU, 1.200 adım) | İzinli | 4 s | 0,65 | 191 | 71 | 0 | 51 | 0,843 | 0,587 |
| `gece_mn10`, en iyi ağırlık | İzinli | 1 s | 0,85 | 217 | 45 | 0 | 51 | 0,906 | 0,869 |
| `gece_mn10_ek`, son ağırlık | İzinli + MUSAN + rüzgâr | 5 s | 0,80 | 237 | 25 | 0 | 51 | **0,950** | **0,963** |

### Kalibrasyon B · 375 klip (252 drone, 123 drone yok)

Önceki deneyin ITU ve Flip kalibrasyon kesitleri. Konuşma işaretli kalibrasyon kayıtları da burada. Bu yüzden yalnız ikinci görüş olarak kullanıldı ve yayımlanmaz.

| Aday | Ortalama | Eşik | TP | FN | FP | TN | Klip F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Depodaki mn10 (`d8fb410`) | 4 s | 0,85 | 199 | 53 | 0 | 123 | 0,883 |
| `gece_mn10`, en iyi ağırlık | 5 s | 0,80 | 182 | 70 | 0 | 123 | 0,839 |
| `gece_mn10_ek`, son ağırlık | 5 s | 0,80 | 227 | 25 | 0 | 123 | **0,948** |

Ek negatifler iki kalibrasyon setinde de en büyük farkı yarattı. `gece_mn10_ek` iki sette de aynı ayarı (5 s, 0,80) seçti. Depodaki model A'da 0,004 önde, B'de 0,065 geride. İzin zinciri belgelenemediği için depodaki model aday dışı bırakıldı.

### O1 karşılaştırması · önceki adaylar

16 bit TIDL kullanılarak her satır için ayrı karar kuralı seçildi. Toplam ve kaynak ortalaması yanlış alarm oranları en çok %1 olan kurallar arasında kaynak ortalaması yakalama oranı en yüksek olan tercih edildi. Bu sayılar kalibrasyon içindir. Özellikle A grubunda tek yanlış alarm bile sınırı aşar.

| Grup | Model | Ortalama | Eşik | TP | FN | FP | TN | Klip F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Depodaki mn10 (d8fb410) | 2 s | 0,80 | 233 | 29 | 0 | 51 | 0,9414 |
| A | ITU+Flip mn10 | 4 s | 0,65 | 188 | 74 | 0 | 51 | 0,8356 |
| B | Depodaki mn10 (d8fb410) | 4 s | 0,85 | 191 | 61 | 0 | 123 | 0,8623 |
| B | ITU+Flip mn05 | 1 s | 0,75 | 127 | 125 | 1 | 122 | 0,6684 |
| B | ITU+Flip mn10 | 2 s | 0,70 | 188 | 64 | 1 | 122 | 0,8526 |

Depodaki mn10, B grubunda aynı karar kuralıyla bilgisayarda 199, kartta 191 pozitif örneği yakaladı. Bu fark nedeniyle yeni model için de son kararı kartta doğrulayın. Özel kayıtlarda A grubu `tarama-gece.json`, B grubu `tarama.json` dosyalarındadır. 207 kliplik ilk taslak güncel 185 kliplik inceleme paketinden ayrı tutuldu.

**Önceden yazılan değiştirme kuralı (07.05).** `96f12a3` jüri provasından sonra yalnız damıtılmış öğrenci adayı (`gece_ogrenci_mn10`) değerlendirilecek. Öğrenci, `kart_esik.py` kuralıyla iki kalibrasyon setinde de klip F1'de `gece_mn10_ek`'i geçerse ve yanlış alarm 0 kalırsa teslim modeli olur. Aksi halde `gece_mn10_ek` kalır. Test sonuçları bu karara girdi değildir.

**Öğrenci sonucu.** mn40 öğretmen aynı izinli veriyle 2.000 adım eğitildi. Damıtılmış mn10 öğrenci kalibrasyon A'da 0,917 (en iyi ağırlık) ve 0,922 (son ağırlık) aldı. Kalibrasyon B'de 0,867 ve 0,937 (1 yanlış alarm) aldı. Kural sağlanmadığı için teslim modeli `gece_mn10_ek` olarak kaldı. Öğretmen kısa eğitildi. Daha uzun bir öğretmen koşusu B bilgisayarında denenebilir.

## Teslim adayı · `96f12a3` · O1 üzerinde jüri provası

| Bileşen | Değer |
|---|---|
| Commit | `96f12a321e219c18f2368ab8ef442b94f4f946e1`, yerel `gece-17` dalı |
| ONNX SHA-256 | `d0d1370f665abd8304b9c733f22eb066278718f0db21320d724925aa80f93505` |
| Ağ BIN SHA-256 | `39d2a5d6427cd904cdb4ce3d0eba01b94c67274e9d53fea4cbe594dce3db8bc0` |
| G/Ç BIN SHA-256 | `36df252f7949b18c3cb3b1da06499f10c9b1d5e54e194415651c200b8d898299` |
| Karar | Son 5 saniyenin ortalaması 0,80'i geçerse alarm |
| Derleme | 16 bit, 161 / 161 düğüm hızlandırıcıda, 1 alt grafik. 64 örnekte float32 ile karar uyumu 64 / 64, en büyük olasılık farkı 0,026 |
| Ortam | Minimal v2026.3, Ubuntu 22.04.5, t3-gem-o1-edgeai 11.0-3, SDK 11_00_00 |

Kartta çıplak bir Git deposuna gönderilen commit iki kez ayrı klasörlere klonlandı. Her klonda sırayla `olcum/kontrol.py`, `paket_kontrol.py`, `kart_testi.sh --on-kontrol` ve `sudo python3 olcum/calistir.py --takim knowledge` çalıştı. Kartın internet bağlantısı yoktu.

| Adım | 1. klon | 2. klon |
|---|---|---|
| `kontrol.py` | uygun, 0 hata | uygun, 0 hata |
| `paket_kontrol.py` | 0 hata | 0 hata |
| `calistir.py` | başarılı, F1 0,8932 | başarılı, F1 0,8932 |
| Ortalama / p95 gecikme | 30,88 / 31,18 ms | 30,88 / 31,08 ms |
| Kurulum / çalışma | 0,37 / 117,3 s | 0,37 / 117,3 s |

İki TIDL koşusu 185 klibin hepsinde aynı kararı verdi. Aynı klonda CPU ile yapılan değerlendirme 185 kararın 184'ünü eşledi.

### Test paketi sonucu · 185 klip

| Arka uç | TP | FN | FP | TN | Klip F1 | Kesinlik | Duyarlılık | Yanlış alarm | Pencere/s | Ort. ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TIDL (C7x/MMA) | 92 | 12 | 10 | 71 | **0,8932** | 0,902 | 0,885 | %12,3 | 32,38 | 30,88 |
| CPU, 4 iş parçacığı | 93 | 11 | 10 | 71 | 0,8986 | 0,903 | 0,894 | %12,3 | 14,31 | 69,86 |

İlk alarm ortancası 5,0 saniye. Karar 5 saniyelik ortalamaya dayandığı için yakalanan kliplerde bu en kısa süredir.

| Kaynak | Drone | Yakalanan | Drone yok | Yanlış alarm | Not |
|---|---:|---:|---:|---:|---|
| DJI Flip | 32 | 30 | 29 | 10 | Yanlış alarmların hepsi üç arka plan kaydından (`arka-09`, `arka-10`, `arka-11`). Eğitimle aynı dizi ve saha. |
| ITU ARIS | 25 | 25 | 6 | 0 | Eğitimle aynı saha ve mikrofon, farklı zaman aralığı. |
| DDL Surrey | 19 | 18 | 0 | 0 | Negatif yok. |
| Svanström | 28 | 19 | 46 | 0 | Eğitimde hiç kullanılmayan kaynak, farklı mikrofon ve saha. |

Bu sonuçlar ayar seçiminden sonra alındı. Model ve eşik bunlara göre değiştirilmedi. Flip yanlış alarmları üç kayıtta toplandığı için klip sayısı bağımsız olay sayısı gibi okunmamalı. Svanström'deki düşük yakalama, görülmemiş mikrofon ve sahada genellemenin sınırını gösteriyor.

### Aynı modelde hız · `kart_testi.sh --on-kontrol`

`src/hiz_olcum.py`, sentetik girdi. Log-mel her arka uçta CPU'da yaklaşık 10 ms.

| Arka uç | Model ort. / p95 | Log-mel dahil | CPU payı |
|---|---:|---:|---:|
| CPU, 1 iş parçacığı | 81,40 / 81,91 ms | 91,35 ms | %18,2 |
| CPU, 4 iş parçacığı | 50,55 / 51,08 ms | 60,50 ms | %42,1 |
| TIDL | 20,00 / 20,10 ms | 29,95 ms | %2,1 |

Model süresinde dört iş parçacıklı CPU'ya göre **2,53 kat**, log-mel dahil **2,02 kat** hızlanma var. TIDL'de süreç CPU payı %42'den %2'ye iniyor. Uygulama 500 ms'de bir pencere işliyor; TIDL ile pencere başına 30 ms kullanılıyor.

### Teslim adayıyla 15 dakikalık WAV provası

17 Aralık 07.20–07.35 arasında ikinci jüri klonunda `96f12a3` ile `src/wav_prova.sh` çalıştırıldı. Girdi, ilk teknik provada kullanılan ve İTÜ kalibrasyon kayıtlarından oluşturulan aynı 900 saniyelik WAV dosyasıydı. TIDL, 1.800 pencerenin tamamını işledi. İlk ve son pencere arasında 899,5 saniye geçti.

| Ortalama | p95 | En uzun işlem | 500 ms ve üzeri |
|---:|---:|---:|---:|
| 31,01 ms | 31,17 ms | 32,55 ms | 0 / 1.800 |

Bu ölçüm sürekli işlem yükünü sınar. Tekrarlanan kayıtlar yeni test verisi sayılmaz. USB mikrofon ve sahadaki ses tamponu henüz sınanmadı. Özel ham kayıt `kart/juri-96f12a3-2/wav15/1.csv` altında.

## 17 Aralık sabah · v2 (`9a34636`): gündelik zor negatifler, Kielce ve 1 saniyelik karar

**Neden?** Takım değerlendirmesinde üç zayıflık yazıldı: test seti eğitimle aynı sahalara yakındı, gündelik seslerde yanlış alarm ölçülmemişti, alarm 5 saniye gecikiyordu. Model ve veri değişiklikleri [eğitim kaydında](../training/README.md).

**Kalibrasyon (O1, TIDL, 765 klip).** 351 drone ve 414 drone yok; negatiflerin 363'ü FSD50K gündelik sesi. Önceki teslim adayı bu sette en iyi ayarıyla F1 0,851'de kaldı (laptop CPU). v2'nin iki ağırlığı:

| Ortalama | v2 ağırlığı | Eşik | TP | FP | Klip F1 | Kaynak ort. yakalama | İlk alarm |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1 s** | **son** | **0,95** | **318** | **1** | **0,949** | **0,915** | **1,0 s** |
| 2 s | en iyi | 0,90 | 319 | 3 | 0,948 | 0,892 | 2,0 s |
| 3 s | son | 0,90 | 313 | 0 | 0,943 | 0,910 | 3,0 s |
| 4 s | en iyi | 0,80 | 329 | 4 | 0,962 | 0,928 | 4,0 s |
| 5 s | en iyi | 0,80 | 324 | 4 | 0,954 | 0,922 | 5,0 s |

08.00'de v2 görülmeden yazılan kural, en iyiye (0,928) 2 puan yakın ayarlar içinden en kısa ortalamayı seçti: son ağırlık, 1 s, 0,95.

**8 bit TIDL.** Önceki teslim adayı 8 bit derlendiğinde model süresi 5,59 ms'ye indi (16 bitte 20,0 ms). Derleme doğrulamasında 64 girdinin yalnız 40'ında float32 ile aynı karar çıktı. En büyük olasılık farkı 0,56. Kalibrasyon taramasında C7x yanıt vermez oldu ve kart yeniden başlatıldı. 8 bit kullanılmadı.

### Test paketi v2 · 402 klip · iki temiz klon

Test paketine 62 Kielce Łapalice ve 155 FSD50K eval klibi eklendi. Bu sahalar, dronelar ve kayıtçılar eğitimde yok. Önceki 185 klip aynı kaldı.

| Adım | 1. klon | 2. klon |
|---|---|---|
| `kontrol.py` / `paket_kontrol.py` / ön kontrol | 0 / 0 / 0 | 0 / 0 / 0 |
| `calistir.py` | başarılı, F1 0,9235 | başarılı, F1 0,9235 |
| Ortalama / p95 | 30,99 / 31,92 ms | 30,98 / 31,91 ms |
| Kurulum / çalışma | 0,37 / 253,1 s | 0,37 / 253,1 s |

İki klonun `tahminler.json` dosyaları bayt bayt aynı (SHA-256 `0313d8c3…`). CPU değerlendirmesi 402 kararın 401'ini eşledi.

| Arka uç | TP | FN | FP | TN | F1 | Yanlış alarm | İlk alarm | Ort. ms | Pencere/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TIDL | 151 | 15 | 10 | 226 | 0,9235 | %4,24 | 1,0 s | 30,99 | 32,27 |
| CPU, 4 iş parçacığı | 150 | 16 | 10 | 226 | 0,9202 | %4,24 | 1,0 s | 70,33 | 14,22 |

| Kaynak | TP / drone | FP / drone yok |
|---|---:|---:|
| Kielce Łapalice | 62 / 62 | — |
| ITU ARIS | 25 / 25 | 0 / 6 |
| DDL Surrey | 17 / 19 | — |
| DJI Flip | 30 / 32 | 10 / 29 (üç arka plan kaydı) |
| Svanström | 17 / 28 | 0 / 46 |
| FSD50K | — | 0 / 155 |

Hız (`kart_testi.sh --on-kontrol`, sentetik girdi): TIDL 20,09 / 20,65 ms model, 29,91 ms log-mel dahil, CPU payı %2,1. CPU 4 iş parçacığı 52,81 / 73,91 ms, 62,63 ms, %43,0. CPU 1 iş parçacığı 81,45 / 84,24 ms, 91,26 ms, %18,2.

**Önceki adayla aynı testte (yalnız karşılaştırma).** `96f12a3` kendi ayarıyla (5 s, 0,80) aynı 402 klipte TIDL ile: TP 133, FN 33, FP 13, TN 223, F1 0,8526. Kielce Łapalice 41/62, FSD50K 3/155 yanlış alarm (motor ve makine 1, taşıt 2), Svanström 19/28, ilk alarm 5 s. Model seçimi bu ölçümden önce kalibrasyonla yapılmıştı.

## 17 Aralık öğle · v3 (`0d5114e`): DroneNoise ve parça düzeyinde konuşma ayıklama

**Neden?** v2'de Svanström yakalaması 17/28, Flip arka plan yanlış alarmı 10/29 kaldı. Bu klipler test setinde olduğu için onlara bakarak ayar yapılmadı. Genel çözüm denendi: daha çok saha, mikrofon ve drone tipi. Ayrıntılar [eğitim kaydında](../training/README.md).

**Kalibrasyon (O1, TIDL, aynı 765 klip).** v2 ve v3a aynı kuralla birlikte değerlendirildi. En yüksek kaynak ortalaması yakalama v3a 4 s / 0,70'te (0,955). Kural 2 puan içindeki en kısa ortalamayı seçti: v3a, 2 s / 0,85, TP 319, FP 2, F1 0,949, kaynak ortalaması 0,940. v3b (`--ortam` artırması) CPU'da 0,915 ve 0,948'de kaldı, derlenmedi.

**Derleme.** 16 bit, 161/161 düğüm, 64 girdide karar uyumu 63/64, en büyük olasılık farkı 0,076.

### Test paketi v3 · 412 klip · iki temiz klon

10 DroneNoise DJI Mini 3 Pro klibi eklendi (drone tipi eğitimde yok). Önceki 402 klip aynı.

| Adım | 1. klon | 2. klon |
|---|---|---|
| `kontrol.py` / `paket_kontrol.py` / ön kontrol | 0 / 0 / 0 | 0 / 0 / 0 |
| `calistir.py` | başarılı, F1 0,9398 | başarılı, F1 0,9398 |
| Ortalama / p95 | 30,90 / 31,14 ms | aynı koşul |

İki klonun `tahminler.json` dosyaları bayt bayt aynı (SHA-256 `e60ccf77…`). CPU değerlendirmesi 412 kararın hepsini eşledi (F1 0,9398, 69,9 ms, 14,3 pencere/s).

| Kaynak | TP / drone | FP / drone yok |
|---|---:|---:|
| Kielce Łapalice | 62 / 62 | — |
| DroneNoise Mini 3 Pro | 10 / 10 | — |
| ITU ARIS | 25 / 25 | 0 / 6 |
| DDL Surrey | 18 / 19 | — |
| DJI Flip | 30 / 32 | 6 / 29 |
| Svanström | 19 / 28 | 0 / 46 |
| FSD50K | — | 3 / 155 (motor 1, taşıt 1, doğa 1) |

Toplam TP 164, FN 12, FP 9, TN 227; kesinlik 0,948, duyarlılık 0,932, yanlış alarm %3,8, ilk alarm ortancası 2,0 s.

**Aynı 412 klipte v2 (yalnız karşılaştırma).** `9a34636` kendi ayarıyla (1 s, 0,95): TP 161, FN 15, FP 10, TN 226, F1 0,9280. Svanström 17/28, Flip arka plan 10/29, FSD50K 0/155, DroneNoise 10/10.

Hız (`kart_testi.sh --on-kontrol`): TIDL 20,03 / 20,44 ms model, 29,94 ms log-mel dahil, CPU payı %2,1. CPU 4 iş parçacığı 49,91 / 50,33 ms. CPU 1 iş parçacığı 81,86 / 82,27 ms.

<a id="teslim-v3a"></a>

## 17 Aralık akşam · Teslim sürümü `6c861e2` (model v3, düzeltmelerden sonra)

Codex'in salt okunur incelemesindeki bulgular düzeltildi. Model ve karar ayarı v3 ile aynı (2 s, 0,85).

- **Kaynak örtüşmesi:** Flip'in eğitimdeki hoparlör kayıtlarında çalınan üç FSD50K sesinin özgün hali test oturumuydu. Oturumlar `haric` yapıldı, pakette bulunan iki klip (ikisi de doğru negatif) çıkarıldı. 410 klip.
- **Kod:** Mikrofon yedeği düzeltildi (kartta denendi: `sounddevice` yoksa `arecord`a geçiyor, cihaz yoksa açık hata veriyor). Sonuç dosyasına `tidl_aktif` ve `cpu_is_parcacigi` eklendi. Kısa klipte karar kuralı canlı uygulamayla aynı yapıldı.
- **Önceki CPU etiketi:** Önceki CPU değerlendirmeleri (69,9 ms) varsayılan 2 iş parçacığıyla yapılmıştı; bu koşuda açıkça 4 iş parçacığı kullanıldı.

| Adım | 1. klon | 2. klon |
|---|---|---|
| `kontrol.py` / `paket_kontrol.py` / ön kontrol | 0 / 0 / 0 | 0 / 0 / 0 |
| `calistir.py` | başarılı, F1 0,9398 | başarılı, F1 0,9398 |

İki klonun `tahminler.json` dosyaları bayt bayt aynı (SHA-256 `63e62d8d…`). CPU (4 iş parçacığı) 410 kararın hepsini eşledi.

| Arka uç | TP | FN | FP | TN | F1 | Yanlış alarm | İlk alarm | Ort. / p95 ms | Pencere/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TIDL (`tidl_aktif` 1) | 164 | 12 | 9 | 225 | 0,9398 | %3,85 | 2,0 s | 30,90 / 31,17 | 32,36 |
| CPU, 4 iş parçacığı | 164 | 12 | 9 | 225 | 0,9398 | %3,85 | 2,0 s | 61,09 / 62,03 | 16,37 |

Hız (sentetik): TIDL 19,98 / 20,06 ms model, 29,92 ms log-mel dahil, CPU payı %2,1. CPU 4 iş parçacığı 50,19 / 50,60 ms, 60,13 ms, %42,1. CPU 1 iş parçacığı 81,69 / 82,13 ms, 91,63 ms, %18,3.

Flip negatiflerinde ayrım: gerçek arka plan 12 klipte 6 yanlış alarm (`arka-09` 3/4, `arka-10` 0/4, `arka-11` 3/3, ağaçta rüzgâr 0/1), hoparlör kayıtları 17 klipte 0. Mesafe: ≤ 15 m 71/71, 16–30 m 12/12, 31–60 m 17/17, 61–100 m 5/7, > 100 m 5/6.

## 19 Aralık · Model v6 (Freesound'dan görülmemiş drone tipleri)

Model `v6_mn10` son ağırlık, 16 bit TIDL, karar 2 s / 0,90. Seçimin gerekçesi ve ön kayıttan sapma [eğitim kaydında](../training/README.md#19-aralık--v6-freesounddan-görülmemiş-dronelar-teslim-modeli). Ölçümler O1'de, internetsiz. Temiz klondan jüri provası (`9a10e28`): `kontrol.py`, `paket_kontrol.py` ve ön kontrol 0 hata, `calistir.py` başarılı, `drone_F1_klip = 0.9345`, `tidl_aktif` 1.

**Derleme.** 161/161 düğüm C7x/MMA'da, tek alt grafik. 64 girdide float32 ile karar uyumu 64/64, en büyük olasılık farkı 0,087, ortalama fark 0,021.

**Kalibrasyon `kal-v6` (1.035 klip), O1 TIDL.** CPU'daki pencere olasılıklarından en büyük fark 0,396, ortalama 0,021.

| Model, ayar | TP / 568 | FP / 467 | DDL / 10 | Flip / 223 | Freesound / 73 | Glasgow, İTÜ, Kielce / 262 | İlk alarm ortancası |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3a, 2 s / 0,85 | 490 | 2 | 9 | 192 | 27 | 262 | 2 s |
| v6, 2 s / 0,90 | 499 | 4 | 6 | 178 | 53 | 262 | 2 s |

**Test paketi (410 klip), bir kez.**

| Arka uç | TP | FN | FP | TN | F1 | Yanlış alarm | İlk alarm | Ort. / p95 ms | Pencere/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TIDL (`tidl_aktif` 1) | 164 | 12 | 11 | 223 | 0,9345 | %4,70 | 2,0 s | 30,71 / 32,52 | 32,56 |
| CPU, 2 iş parçacığı | 165 | 11 | 10 | 224 | 0,9402 | %4,27 | 2,0 s | 69,67 / 73,22 | 14,35 |

TIDL ve CPU 410 kararın 408'inde eşleşti. TIDL `tahminler.json` SHA-256 `c533aa30d61019ba…`.

Kaynak bazında (TIDL): Kielce 62/62, DroneNoise 10/10, ITU 25/25 (FP 0/6), DDL 15/19, Flip 29/32 (FP 7/29: `arka-09` 2, `arka-10` 2, `arka-11` 3; hoparlör kayıtları 0/17), Svanström 23/28 (FP 1/46, helikopter), FSD50K FP 3/153 (motor ve makine 2/38, taşıt 1/40). Mesafe: ≤ 15 m 71/71, 16–30 m 12/12, 31–60 m 16/17, 61–100 m 5/7, > 100 m 2/6.

**Laptop mikrofonuyla canlı deneme.** Laptop mikrofonu SSH ile panele bağlandı. Telefon hoparlöründen çalınan drone sesi panele yaklaşık −60 dBFS'de ulaştı ve alarm oluşmadı. Sessiz odada (−56 dBFS) 20 s'lik kayıtta pencere olasılığı CPU'da v3a için ort. 0,07 / en çok 0,17, v6 için 0,13 / 0,46; `--dusuk-seviye` açıkken v3a 0,19 / 0,76, v6 0,23 / 0,66. Bu düzenek mikrofon ölçümü yerine geçmez; USB mikrofonla saha ölçümü bekleniyor.

## 20 Aralık · v6: hızlandırıcı profili, log-mel hızlandırması, güven aralığı, saatlik yanlış alarm

Ayrıntılar ve kart çıktıları [kart_olcumu_20261220](kart_olcumu_20261220/README.md) klasöründe; sıkıştırma denemeleri [derleme/deneyler](../derleme/deneyler/README.md) altında. Model ve eşik değişmedi.

- **Jüri provası (`1d42ef9`, iki temiz klon):** `kontrol.py`, `paket_kontrol.py` ve ön kontrol 0 hata, `calistir.py` başarılı, `drone_F1_klip = 0.9345`, `tidl_aktif` 1. `tahminler.json` 19 Aralık'takiyle bayt bayt aynı (`c533aa30…`). Pencere başına 27,36 / 27,51 ms ve 27,36 / 27,53 ms, 36,5 pencere/s (19 Aralık 30,71 / 32,52 ms).
- **Hız (sentetik):** TIDL 19,79 / 19,88 ms model, 26,67 ms log-mel dahil, CPU payı %1,5. Log-mel 9,87 → 6,88 ms; mel filtreleri 16'lık bloklarla çarpılıyor, test paketinin 8.200 penceresinde çıktı bit bit aynı.
- **Katman profili (16 bit, `debug_level 1`):** 18,54 milyon çevrimin %66'sı `features.13-15`'teki üç 5×5 depthwise evrişimde (toplam MAC'in %1,5'i).
- **Sıkıştırma:** Tam 8 bit en iyi %97,1 karar uyumu (ölçüt %99). Yalnız depthwise blokları 8 bit olan karışık ağ %99,2 uyum ve 7,79 ms verdi, ama ardından 16 bit ağ yüklenince C7x iki kez yanıtsız kaldı. Teslim 16 bit.
- **Güven aralığı (oturum düzeyinde, 10.000 bootstrap):** F1 0,894–0,970, duyarlılık 0,883–0,980, yanlış alarm oranı %1,5–9,0.
- **Kesintisiz negatif akış (234 klip, 39 dakika, `9a10e28`):** 15 alarm başlangıcı, saatte 23,1 (Poisson %95: 12,9–38,1). Flip arka plan 9, FSD50K 4 (saatte 9,4), Svanström helikopteri 2, ITU 0. Ortalama 30,68 ms, p95 32,46 ms, tampon taşması 0.
