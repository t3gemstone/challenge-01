# KnowlEdge · Kart üzerinde akustik drone tespiti

USB mikrofonla alınan ortam sesini T3 Gemstone O1 üzerinde sınıflandıran, internetsiz çalışan uygulama. Model ve TIDL derlemesi repoda.

| O1'de internetsiz ölçüm · model v6 | Sonuç |
|---|---|
| Test paketi, 410 klip, jüri betiği | Drone F1 **0,934** · yakalama 164/176 · yanlış alarm 11/234 |
| Eğitimde olmayan saha ve drone tipleri | 72/72 drone klibi (34 oturum ve uçuş olayı); hiç görülmemiş Svanström kaynağında 23/28 |
| Gündelik sesler (FSD50K) | 153 klipte 3 yanlış alarm |
| İlk alarm ortancası | **2 s** (yakalanan kliplerde) |
| Pencere başına süre | **27 ms**; sinir ağının 161 düğümünün tamamı C7x/MMA'da |
| Kesintisiz negatif akış, 39 dakika | Saatte 23 yanlış alarm (zor negatifler bilerek fazla), gündelik seslerde saatte 9 |
| Kablosuz mikrofonla canlı deneme | 10 dakika kesintisiz, pencere başına 28 ms; hoparlörden çalınan drone sesinde alarm |
| Demo videosu | [YouTube](https://youtu.be/7eFiA2c9zL8): O1, kablosuz mikrofon ve canlı panel, tek çekim |

Ayrıntılar [ölçüm günlüğünde](docs/olcum.md) ve [20 Aralık kart çıktılarında](docs/kart_olcumu_20261220/README.md).

[Canlı panel ve saha raporu](docs/saha.md) · [Uygulama](src/README.md) · [Eğitim](training/README.md) · [Test paketi](test-seti/README.md) · [Ölçümler](docs/README.md)

**19 Aralık · Model v6.** Freesound'dan elle seçilmiş, izni açık drone kayıtları eklendi. Eğitimde hiç duyulmamış drone tiplerinden oluşan 73 kalibrasyon klibinde yakalama O1'de 27'den 53'e çıktı; karar eşiği 0,90. Testte F1 0,940'tan 0,934'e indi, toplam yakalama aynı kaldı. Seçim önceden yazılan kuraldan ayrılıyor; [gerekçe ve iki modelin karşılaştırması](training/README.md#19-aralık--v6-freesounddan-görülmemiş-dronelar-teslim-modeli).

**19 Aralık · Canlı panel ve çevrimdışı rapor.** Panel sinyal seviyesini, karar için kalan süreyi ve son beş alarmı gösterir. Oturum sonunda CSV ve JSON'dan üretilen etkileşimli HTML raporunda her alarmın skorunu, ses seviyesini ve işlem süresini inceleyebilirsiniz. 20 Aralık'ta O1'de kablosuz yaka mikrofonuyla canlı denendi ([sonuçlar](docs/saha.md#20-aralık--kablosuz-mikrofonla-canlı-deneme)).

## Problem ve kullanım senaryosu

Küçük drone'lar alçakta ve görüş dışında uçtuğunda kameradan önce sesleri fark edilir. Zorluk, pervane ve motor sesini gündelik hayattaki benzer seslerden ayırmaktır: fan, matkap, motosiklet, araba, uçak, böcek vızıltısı, rüzgâr, yürüyen ya da alkışlayan kalabalık. KnowlEdge bu ayrımı cihaz üzerinde yapar ve görsel uyarı verir. Çıkarım için bulut servisi gerekmez, ses cihazdan çıkmaz. İsteğe bağlı CSV kaydı zaman, olasılık, alarm ve işlem süresini tutar.

## Donanım düzeneği

- **Kart** T3 Gemstone O1, TI AM67A (J722S): 4 × Cortex-A53, 2 × C7x DSP + MMA.
- **Giriş** USB ses girişi, 16 kHz mono. Canlı denemede kablosuz yaka mikrofonu kullanıldı: alıcısı O1'in USB-C girişinde USB ses kartı olarak görünür (tek kanal 48 kHz; ALSA `plughw` 16 kHz'e çevirir). Vericinin gürültü engellemesi ve alıcının otomatik kazancı kapalı ([kurulum](docs/saha.md#kartta-mikrofonla-başlatma)). Jüri provası WAV dosyalarıyla yapıldı. Düzenek fotoğrafı henüz eklenmedi.
- **Çıkış** Terminalde ya da HDMI ekranda kayan spektrogram, skor çizgisi, alarm şeridi ve işlem süresi. İsteğe bağlı LED ve ses kaydetmeyen oturum raporu.

```text
USB mikrofon → 0,5 s pencere → log-mel 128×51 (CPU, NumPy) → mn10 (C7x/MMA, TIDL 16 bit) → son 2 s ortalaması > 0,90 → alarm
```

## Kurulum ve çalıştırma

Referans ortam Gemstone OS Minimal v2026.1, Ubuntu 22.04 ve Edge AI 11.0 (`t3-gem-o1-edgeai`). NumPy ve TIDL sağlayıcılı ONNX Runtime bu pakette hazır gelir; bu yüzden `requirements.txt` ve `apt.txt` boş. ONNX dosyası ve `model/artifacts/` repoda olduğundan kurulumda indirme yapılmaz.

**Ölçüm kartının ortamı.** Minimal v2026.3 (referanstan farklı), Ubuntu 22.04.5, çekirdek 6.12.24-ti, `t3-gem-o1-edgeai` 11.0-3, `arm-tidl-j722s` 11.0.0-2, `t3-edgeai-firmware` 11.0.1, SDK 11_00_00, ONNX Runtime 1.15.0, NumPy 1.26.4. TIDL kitaplığı ve C7x yazılımı Edge AI 11.0 paketinden geldiği için referans imajda aynı olması beklenir; v2026.1 imajında ayrıca denenmedi. [Tam döküm](docs/kart_olcumu_20261220/ortam.txt)

Repo kökünde, kart ortamında çalıştırın:

```bash
# Canlı mikrofon (Minimal imajda arecord için: sudo apt install alsa-utils)
sudo bash -c 'source /opt/t3-edgeai-env && python3 takimlar/knowledge/src/dinle.py --arayuz'
# Mikrofon yerine bir WAV dosyasını gerçek zamanlı akıtmak için
sudo bash -c 'source /opt/t3-edgeai-env && python3 takimlar/knowledge/src/dinle.py --wav ornek.wav'
```

Test paketiyle değerlendirme ve denetimler:

```bash
python3 takimlar/knowledge/training/paket_kontrol.py
python3 olcum/kontrol.py --takim knowledge
sudo python3 olcum/calistir.py --takim knowledge
```

## Model

**EfficientAT MobileNetV3 mn10**, 4,2 milyon parametre, 16,8 MB ONNX (opset 11). AudioSet'te ön eğitilmiş ağın 527 sınıflı çıkış katmanı `drone_yok` ve `drone` için yeni bir katmanla değiştirildi, ardından ağın tamamı ince ayardan geçti. Squeeze-excitation bloklarındaki doğrusal katmanlar TIDL uyumu için eşdeğer 1×1 evrişimlere çevrildi (`training/onnx_aktar.py`).

**Eğitim verisi.** Yalnız izni açık kaynaklar kullanıldı. Her kayıt için lisans kanıtı ve SHA-256 tutuldu. Ayrıntılar [eğitim kaydında](training/README.md).

| Kaynak | Rolü | Miktar (eğitim) | Lisans |
|---|---|---:|---|
| [ITU ARIS](https://doi.org/10.5281/zenodo.22682339) | drone ve ortam | 23 kayıt | CC BY 4.0 |
| [DJI Flip 16 kanallı set](https://doi.org/10.5281/zenodo.23613504) (kayıt başına tek kanal) | drone, ortam, yeniden kaydedilmiş zor negatifler | 142 kayıt | CC BY 4.0 |
| [DDL Surrey](https://doi.org/10.5281/zenodo.6459183) | uzak drone | 39 blok | CC BY 4.0 |
| [Kielce UAV](https://doi.org/10.5281/zenodo.15190811) | 11 farklı drone, Polonya'da üç saha | 96 kayıt (58'inin konuşmasız kısmı) | CC BY 4.0 |
| [DroneNoise](https://doi.org/10.17866/rd.salford.22133411.v3) (Salford) | FPV, Mavic 3, Yuneec; İskoçya, yerdeki mikrofon dizisi | 33 kayıt | CC BY 4.0 |
| [FSD50K](https://doi.org/10.5281/zenodo.4060432) (yalnız CC0 / CC BY klipler) | gündelik zor negatifler: motor, taşıt, doğa, yürüme ve kalabalık, ev, uyarı | 2.123 klip, 5,3 sa | CC0 1.0, CC BY 3.0 |
| [MUSAN noise](https://www.openslr.org/17) | gürültü negatifi ve karıştırma | 3,5 sa | CC BY 4.0 |
| [Freesound](https://freesound.org) (elle seçilmiş klipler, [liste](training/freesound_v6.csv)) | görülmemiş drone tipleri; helikopter, uçak, scooter zor negatifleri | 53 drone kaydı, 7 negatif | CC0 1.0, CC BY 3.0 / 4.0 |
| [RWTH rüzgâr](https://www.iks.rwth-aachen.de/forschung/tools-downloads/databases/wind-noise-database/) | rüzgâr negatifi | 8 dk | MIT |

**Kişisel veri.** Bütün kayıtlar AudioSet konuşma sınıflarıyla 10 saniyelik parçalar halinde tarandı (`training/konusma_tara.py`). İşaretlenen parçalar Whisper ile ikinci kez kontrol edildi. Konuşmalı parçalar ve komşuları eğitimden çıkarıldı; konuşma içeren kalibrasyon ve test kayıtları tamamen dışarıda bırakıldı. Kielce'deki operatör konuşmaları için eşik ayrıca sıkılaştırıldı.

**Eğitim.** Laptoptaki bir RTX 3050'de 6.000 adım (13 dakika; son ağırlık): batch 128, kaynak başına dengeli örnekleme, mikrofon tepkisi, gürültü karıştırma ve SpecAugment artırmaları. Daha önce DADS ve ESC-50 içeren havuzlarla eğitilmiş modeller lisans belirsizliği nedeniyle teslimden çıkarıldı.

**Karar kuralı ve gecikme.** Her yarım saniyede bir pencere işlenir. Son 2 saniyedeki (4 pencere) drone olasılıklarının ortalaması 0,90'ı geçerse alarm verilir. Ayar 1.035 kalibrasyon klibinde seçildi (568 drone, 467 drone yok) ve O1'in TIDL çıktısıyla doğrulandı. Ölçüt:
1. Ortalama süresi en çok 2 s olmalı.
2. Yanlış alarm toplamda ve kaynak ortalamasında en çok %1 olmalı.
3. Bu ayarlar içinde en çok drone yakalayan seçilir.

Bu ölçüt kalibrasyon sonuçları görüldükten sonra kondu. Önceden yazılan kural v3a'da kalmayı söylüyordu. Ekip görülmemiş drone tiplerini kaçırmamayı ve kısa tepki süresini öne aldı. [Ayrıntılar](training/README.md#19-aralık--v6-freesounddan-görülmemiş-dronelar-teslim-modeli)

| Model, ayar (O1, TIDL, kalibrasyon) | Drone yakalama | Görülmemiş drone (Freesound) | Yanlış alarm | İlk alarm |
|---|---:|---:|---:|---:|
| v3a, 2 s / 0,85 (önceki teslim) | 490 / 568 | 27 / 73 | 2 / 467 | 2 s |
| **v6, 2 s / 0,90** | **499 / 568** | **53 / 73** | **4 / 467** | **2 s** |

Buradaki ilk alarm, yakalanan kliplerde klibin başından alarma kadar geçen süredir (karar penceresi dolmadan alarm verilmediği için en az 2 s). Daha uzun ortalama biraz daha fazla drone yakalar ama alarmı geciktirir. Sesin pencereye girmesi ve ekrana yansıması dahil uçtan uca gecikme canlı mikrofonla ayrıca ölçülmeli.

**Neden klip F1?** Görevde iki hata da maliyetli: kaçırılan drone güvenlik açığı, yanlış alarm ise sistemin kapatılmasına yol açar. F1 ikisini birlikte cezalandırır. 10 saniyelik klipte en az bir alarm "drone" kararı sayılır; bu, uygulamanın gerçek davranışıdır. F1 drone kliplerinin oranına bağlıdır: test setinde kliplerin %43'ü drone, gerçek hayatta drone çok daha seyrek olduğu için aynı yakalama ve yanlış alarm oranlarıyla sahadaki kesinlik ve F1 daha düşük olur. Bu yüzden F1'in yanında sınıf oranından bağımsız olan yakalama (duyarlılık) ve negatif kliplerdeki yanlış alarm oranı, kaynak, mesafe ve ses kategorisi bazında sonuçlar verilir. Saat başına yanlış alarm, negatif test klipleri kesintisiz akış yapılarak ölçüldü (aşağıda); mikrofonla uzun saha kaydı henüz yok.

**Veri ayrımı.** [Oturum listesi](training/oturumlar.csv) her kaydı test, kalibrasyon ya da eğitime atar; aynı oturum iki bölüme girmez. Bölümler arasında birebir aynı ses bloğu bulunmadı (`training/ayrim_kontrol.py`).
- **ITU ARIS:** Üç bölüm aynı saha ve mikrofonun farklı zaman aralıklarıdır.
- **Flip:** Drone uçuşları gün bazında ayrıldı.
- **Kielce:** Saha bazında ayrıldı; Łapalice sahası ve oradaki dört drone yalnız testte.
- **FSD50K:** Kayıtçı bazında ayrıldı; test klipleri eğitimde hiç sesi bulunmayan kişilerden.
- **DroneNoise:** Drone tipi bazında ayrıldı; DJI Mini 3 Pro yalnız testte.
- **Svanström:** Yalnız testte.

**Hızlandırıcıya derleme.** `derleme/` içinde TI edgeai-tidl-tools 11_00_06_00 ile 16 bit derleme. Ağın 161 düğümünün tamamı tek alt grafikte C7x/MMA'da çalışır. 64 kalibrasyon girdisinde float32 ile karar uyumu 64 / 64 (0,5 eşiğiyle), en büyük olasılık farkı 0,087. Bu yüzden eşik CPU'da değil, kartın TIDL çıktısıyla seçildi. Log-mel ve karar CPU'dadır. TIDL sağlayıcısı veya `model/artifacts/` bulunmazsa uygulama aynı modeli CPU'da çalıştırır. Jüri çıktısında `ek_metrikler.tidl_aktif` (1 = TIDL) gerçek arka ucu gösterir.

**Süre nereye gidiyor?** Kartta TIDL katman profili (`debug_level 1`) alındı: 16 bit ağ pencere başına 18,5 milyon C7x çevrimi harcıyor. Son üç bloktaki 5×5 depthwise evrişimler (672–960 kanal, 4×2 boyut) toplam MAC'in %1,5'ini yapıyor ama sürenin **%66**'sını alıyor. [Profil ve denemeler](derleme/deneyler/README.md)

**Sıkıştırma denemeleri (20 Aralık, kural önceden yazıldı).** Kalibrasyondan bağımsız 1.035 kontrol penceresinde 16 bit ile karar uyumu en az %99 olmalı, kartta kilitlenme olmamalı.
- **Tam 8 bit:** Kalibrasyon turunu 5'ten 50'ye çıkarmak uyumu %95'ten %97'ye taşıdı. Kırpma ve bias kalibrasyonu (`accuracy_level 9`) %96'da kaldı. Asimetrik ölçek ile SE bloklarını 16 bitte tutan karışık ayar çöktü (%55). Otomatik karışık hassasiyet ağ üretmedi.
- **Yalnız pahalı depthwise bloklar 8 bit, gerisi 16 bit:** Uyum %99,2, model süresi kartta 20,0 ms'den **7,8 ms**'ye indi (2,6 kat). Ama bu ağdan sonra 16 bit ağ yüklenince C7x iki denemede de yanıtsız kaldı ve kart yeniden başlatıldı. Jüri kartı birden fazla ağ çalıştıracağı için bu risk alınmadı.
- **Girdi eksenlerini takaslamak** (51×128, çekirdekler transpoze, çıktı aynı): yalnız %2 kazanç.

Teslim 16 bit kaldı. Rehberdeki budama, SVD ve 4 bit TIDL'de hız getirmediği, FP16 C7x'te olmadığı için denenmedi. Hızlandırma CPU tarafında yapıldı: mel filtreleri bant başına döngü yerine 16'lık bloklar halinde çarpılıyor. Log-mel 9,7 ms'den 6,8 ms'ye indi; test paketinin 8.200 penceresinde çıktı bit bit aynı. Tek büyük matris çarpımı da denendi; OpenBLAS onu iş parçacıklarına bölüp TIDL'yi beklerken de CPU harcattığı için kullanılmadı.

## Sonuçlar

Tüm sayılar fiziksel O1'de, model v6 ile, internetsiz ölçüldü (önceki 8 bit aday ve gelişim tablosu hariç). Kaynak dosyalar ve koşullar [ölçüm günlüğünde](docs/olcum.md); 20 Aralık çıktıları [ayrı klasörde](docs/kart_olcumu_20261220/README.md).

### Jüri betiğiyle test paketi · 410 klip

[Test paketi](test-seti/README.md): 176 drone, 234 drone yok. ITU ARIS, DJI Flip, DDL Surrey, Kielce (Łapalice), DroneNoise (Mini 3 Pro), Svanström ve FSD50K'nin test bölümlerinden 10 saniyelik klipler.

| Ölçüm | TIDL (C7x/MMA) | CPU (2 iş parçacığı, varsayılan) |
|---|---:|---:|
| Klip F1 | **0,934** | 0,940 |
| F1 %95 güven aralığı (oturum düzeyinde bootstrap) | 0,894–0,970 | — |
| Kesinlik / duyarlılık | 0,937 / 0,932 | 0,943 / 0,938 |
| TP / FN / FP / TN | 164 / 12 / 11 / 223 | 165 / 11 / 10 / 224 |
| Yanlış alarm oranı (negatif klipler) | %4,7 | %4,3 |
| İlk alarm ortancası (yakalanan kliplerde) | 2,0 s | 2,0 s |
| Pencere başına süre, ort. / p95 | 30,7 / 32,5 ms | 69,7 / 73,2 ms |
| Pencere/s | 32,6 | 14,4 |

TIDL ve CPU 410 kararın 408'inde eşleşti (16 bit nicemlemenin eşiğe yakın iki klibi). 20 Aralık'ta log-mel hızlandırmasından sonra (`1d42ef9`) iki temiz klonda `tahminler.json` bayt bayt aynı çıktı; TIDL ile pencere başına 27,4 / 27,5 ms, 36,5 pencere/s. Jüri çıktısında `tidl_aktif` 1. Önceki teslim modeli v3a aynı pakette TIDL ile F1 0,940 (164 / 12 / 9 / 225) vermişti; karşılaştırma [eğitim kaydında](training/README.md#19-aralık--v6-freesounddan-görülmemiş-dronelar-teslim-modeli).

**İlk uyarının dağılımı.** 176 pozitif klibin 149'unda ilk 2 saniye içinde, 153'ünde ilk 3 saniye içinde, 161'inde ilk 5 saniye içinde alarm oluştu. 164 klipte 10 saniye bitmeden alarm verildi. Başlangıç klibin ilk örneğidir. Mikrofonla uçtan uca yanıt süresi ayrıca ölçülmelidir.

**Giriş seviyesine duyarlılık.** v3a ile yapılan ayrı bir CPU deneyinde 573 kalibrasyon klibinin seviyesi 20 dB azaltıldı. Sınırlı kazanç açıldığında yakalama 150/204'ten 200/204'e çıktı. Özgün seviyede yanlış alarm 2/369'dan 3/369'a yükseldiği için deneysel seçenek kapalı tutuldu. [Yöntem ve sınırlar](docs/saha.md)

| Kaynak | Yakalanan / drone | Yanlış alarm / drone yok | Eğitimle ilişkisi |
|---|---:|---:|---|
| Kielce, Łapalice | **62 / 62** | — | Saha ve dört drone eğitimde yok |
| DroneNoise, DJI Mini 3 Pro | **10 / 10** | — | Drone tipi eğitimde yok |
| ITU ARIS | 25 / 25 | 0 / 6 | Aynı saha, farklı zaman |
| DDL Surrey | 15 / 19 | — | Aynı set, farklı uçuşlar |
| DJI Flip | 29 / 32 | 7 / 29 (gerçek arka plan 7 / 12, hoparlör kayıtları 0 / 17) | Aynı saha, farklı gün |
| Svanström | **23 / 28** | 1 / 46 | Eğitimde hiç yok |
| FSD50K gündelik sesler | — | 3 / 153 | Eğitimdeki kişilerden hiçbir ses yok |

FSD50K kategorilerinde yanlış alarm: motor ve makine 2/38, taşıt 1/40, doğa ve hava 0/31, ev ve gündelik 0/16, uyarı ve müzik 0/15, yürüme, alkış ve kalabalık 0/13.

**Güven aralığı.** Aynı kayıt oturumundan gelen klipler birbirine benzediği için 204 oturum yerine konarak yeniden örneklendi (10.000 kez, `training/guven_araligi.py`). F1 %95 aralığı 0,894–0,970, duyarlılık 0,883–0,980, yanlış alarm oranı %1,5–9,0. Klip düzeyinde aralık daha dar (F1 0,905–0,960) ama klipleri bağımsız saydığı için iyimser.

**Kesintisiz akışta saatlik yanlış alarm.** Test paketinin 234 drone olmayan klibi (39 dakika) art arda tek WAV yapıldı ve kartta canlı uygulamanın akışıyla TIDL'de işlendi (`training/negatif_akis.py`, `dinle.py --drone-yok`). 15 alarm başlangıcı oldu: **saatte 23** (%95 aralığı 13–38). Bunların 9'u akışın 4,8 dakikasını oluşturan Flip arka plan kayıtlarında, 2'si Svanström helikopterinde, 4'ü FSD50K motor ve taşıt kliplerinde. FSD50K gündelik seslerinde oran saatte 9,4 (25,5 dakika). Klipler art arda eklendiği için bu sürekli bir saha kaydı değil; zor negatifler bilerek fazla. [Rapor](docs/kart_olcumu_20261220/negatif_akis_ozet.json)

**Mesafe.** Mesafesi bilinen 113 drone klibinde (Kielce, Flip, Surrey):

| Drone'a uzaklık | ≤ 15 m | 16–30 m | 31–60 m | 61–100 m | > 100 m |
|---|---:|---:|---:|---:|---:|
| Yakalanan | 71 / 71 | 12 / 12 | 16 / 17 | 5 / 7 | 2 / 6 |

Kaçırılanlar Flip'in 50, 70 ve 76 m'deki üç klibi ile Surrey'nin 150 m'deki iki, 200 ve 250 m'deki birer klibi. v3a 100 m ötesinde 5/6 yakalıyordu; v6'nın yüksek eşiği uzak ve zayıf seste bedel ödüyor. Uzak mesafede örnek az olduğu için kesin bir menzil iddia edilmez.

**Gürültüde dayanıklılık (19 Aralık, laptop CPU, model v6).** Herkese açık bir YouTube drone karşılaştırma videosunun 179 saniyelik sesi (birkaç DJI modeli) eğitimde kullanılmayan iki gerçek gürültüyle karıştırıldı. Kalabalık sesi test paketindeki FSD50K yürüme, alkış ve kalabalık klipleriydi (13 klip). Şehir trafiği MAVD'nin test konumu Acevedo'dan alındı (otobüs, araba, yaya). Seviyeler videonun sesli bölümlerinin RMS değerine göre ayarlandı. Temiz videoda model 15 ayrı bölgede alarm verdi. Tabloda bu bölgelerden kaçında karışımda da ±2 s içinde alarm oluştuğu görülüyor:

| Drone / gürültü oranı | Kalabalık | Şehir trafiği |
|---|---:|---:|
| +10 dB (drone ~3 kat yüksek) | 13 / 15 | 14 / 15 |
| +5 dB | 12 / 15 | 10 / 15 |
| 0 dB (eşit) | 10 / 15 | 6 / 15 |
| −5 dB (gürültü daha yüksek) | 10 / 15 | 4 / 15 |
| Yalnız gürültü, 179 s | 0 yanlış alarm | 0 yanlış alarm |

Kalabalık sesi drone'u nadiren maskeliyor. Trafik gürültüsü ise drone ile aynı alçak frekanslarda olduğundan, drone gürültüden belirgin yüksek değilse yakalama hızla düşüyor. İki gürültü de tek başına alarm üretmedi. Karışım yazılımla yapıldı; mikrofon, mesafe ve yankı etkileri bu deneyde yok. Referans saniye düzeyinde drone etiketi değil, temiz sesteki alarm bölgeleri.

**Kablosuz mikrofonla canlı deneme (20 Aralık).** Telefon hoparlöründen çalınan drone videoları kablosuz yaka mikrofonuyla O1'e verildi. 605 saniyelik tek oturumda pencere başına ortalama 28,1 ms, p95 28,9 ms; tampon taşması yok. Vericinin gürültü engellemesi ve alıcının otomatik kazancı açıkken alarm 4,5 saniyeden uzun sürmedi; ikisi kapatılınca 8,5–13 saniyelik kesintisiz alarmlar oluştu. Gerçek drone yoktu ve drone sesinin başladığı anlar işaretlenmedi; bu yüzden bu oturumdan yakalama ve yanlış alarm oranı verilmiyor. [Kurulum, tablo ve sınırlar](docs/saha.md#20-aralık--kablosuz-mikrofonla-canlı-deneme)

**Sınırlamalar.**
- **Flip arka plan kayıtları:** 7 yanlış alarmın hepsi aynı sahanın üç arka plan kaydından (`arka-09` 2, `arka-10` 2, `arka-11` 3). Gerçek arka plan kliplerinin yarısında yanlış alarm var; saha arka planı en zayıf negatif türü. Kesintisiz akışta bu kayıtlarda saatte 112 yanlış alarm başlangıcı ölçüldü.
- **Saatlik yanlış alarm:** Zor negatiflerden oluşan 39 dakikalık akışta saatte 23. Gündelik seslerde saatte 9. Gerçek kullanımda alarm sonrası bekleme ya da olay birleştirme gerekebilir; bu kural test sonuçları görüldükten sonra seçilmemesi için değiştirilmedi.
- **Svanström:** Eğitimde hiç görülmeyen bu kaynakta drone yakalama %82 (v3a %68). Farklı mikrofon ve sahada genelleme hâlâ en zayıf nokta.
- **Uzak drone:** 100 m ötesinde 6 klipten 2'si yakalandı.
- **Trafik gürültüsü:** Drone ve trafik sesi eşit düzeydeyken yakalama 15 bölgeden 6'ya iniyor. Kalibrasyon kliplerinin gürültüyle karıştırıldığı ayrı bir testte drone 5 dB yüksekken bile yakalama temiz sesteki %88'den %67–72'ye düştü. New York sokak gürültüsünün 100 kesitinin 3'ünde gürültü tek başına alarm verdi. Gürültülü eğitimle denenen v8 adayları bunu iyileştirmedi ([v8 denemesi](training/README.md#20-aralık-gece--v8-denemesi-trafik-gürültüsüne-dayanıklılık-teslim-değişmedi)).
- **Ortak saha:** ITU ve Flip test klipleri eğitimle aynı saha ve donanımı paylaşıyor.
- **Bağımsız olay sayısı:** Görülmemiş saha ve dronelardaki 72 klip 34 oturum ve uçuş olayından geliyor; DroneNoise'un 10 klibi 3 uçuşa ait ve hepsi askıda uçuş.
- **Önceden görülen sonuçlar:** v3'ün geliştirilmesine bu zayıflıklar yön verdi. Svanström ve Flip arka plan sonuçları önceki sürümlerde görüldüğü için bu iki kaynak artık tam bağımsız sayılmaz. Bu kliplere bakarak ayar yapılmadı; model ve eşik yalnız kalibrasyonla seçildi.

### Aynı modelde hız (sentetik girdi, `src/hiz_olcum.py`)

| Arka uç | Model süresi ort. / p95 | Log-mel dahil | Süreç CPU payı |
|---|---:|---:|---:|
| CPU, 1 iş parçacığı | 81,4 / 82,3 ms | 88,3 ms | %17,6 |
| CPU, 4 iş parçacığı | 54,5 / 102,6 ms | 61,4 ms | %41,1 |
| **TIDL 16 bit (C7x/MMA)** | **19,8 / 19,9 ms** | **26,7 ms** | **%1,5** |
| TIDL 8 bit (önceki aday, seçilmedi) | 5,6 / 5,7 ms | — | — |
| TIDL 8/16 bit karışık (D6b, seçilmedi) | 7,8 / 7,9 ms | — | — |

20 Aralık, `1d42ef9`, jüri provasının ön kontrolü ([çıktılar](docs/kart_olcumu_20261220/README.md)). 8 bit satırları ayrı koşularda yalnız model süresi; iki adayla da C7x bir noktada yanıt vermez oldu. Dört iş parçacıklı CPU'ya göre model süresinde 2,8 kat, log-mel dahil 2,3 kat hızlanma. TIDL'de pencere başına CPU zamanı 7,7 ms; CPU çekirdekleri neredeyse boş kalır. Dört iş parçacıklı CPU'nun p95'i koşudan koşuya 50 ile 103 ms arasında değişti. 15 dakikalık kesintisiz WAV akışında 1.800 pencerenin hiçbiri 33 ms'yi aşmadı (önceki teslim adayı, aynı mimari). v6 ile 39 dakikalık negatif akışta (log-mel hızlandırmasından önce) 4.680 pencerede ortalama 30,7 ms, p95 32,5 ms; tampon taşması ve 500 ms bütçe aşımı olmadı.

### Gelişim

Her sürüm kendi kalibrasyonla seçilmiş ayarıyla, 412 kliplik pakette (sızıntılı iki klip çıkarılmadan önce; karşılaştırma için, seçim her seferinde kalibrasyonla yapıldı):

| Sürüm | Değişiklik | Test F1 | Kielce Łapalice | Svanström | Flip arka plan yanlış alarm | Gündelik ses yanlış alarm | İlk alarm |
|---|---|---:|---:|---:|---:|---:|---:|
| `96f12a3` | İzinli veri, MUSAN ve rüzgâr negatifleri | 0,853\* | 41 / 62 | 19 / 28 | 10 / 29 | 3 / 155 | 5 s |
| `9a34636` | + FSD50K gündelik negatifler, Kielce, gecikmeyi kısaltan karar kuralı | 0,928 | 62 / 62 | 17 / 28 | 10 / 29 | 0 / 155 | 1 s |
| `0d5114e` / `6c861e2` (v3a) | + DroneNoise, parça düzeyinde konuşma ayıklama (daha çok Kielce ve Flip verisi) | 0,940 | 62 / 62 | 19 / 28 | 6 / 29 | 3 / 155 | 2 s |
| **v6** | + Freesound'dan görülmemiş drone tipleri, eşik 0,90 | 0,934† | **62 / 62** | **23 / 28** | 7 / 29 | 3 / 153 | 2 s |

\* 402 klipte; DroneNoise klipleri bu sürümle ölçülmedi. † 410 klipte.

İlk modellerin yüksek doğrulama puanı dış veriye taşınmadı. Eski bir deneyde Svanström kliplerinde %53, ITU ARIS kliplerinde %1 yakalama ölçüldü. Bu yüzden saha ve mikrofon çeşitliliğine, kaynak bazında raporlamaya ve kalibrasyonla ayar seçimine geçildi. DADS, ESC-50 ve Al-Emadi kaynaklı verilerle eğitilmiş eski modeller lisans nedeniyle repodan kaldırıldı.

## Demo videosu

https://youtu.be/7eFiA2c9zL8

T3 Gemstone O1 üzerinde kablosuz mikrofonla tek çekim, kurgusuz canlı çalışma. Sesler hoparlörden çalındı.

## Bu yarışmadaki katkı

- **Eğitim akışı:** AudioSet ön eğitimli EfficientAT ağını drone tespitine uyarlayan akış. Kaynak başına dengeli örnekleme ve mikrofon tepkisi artırması yapar.
- **İzinli veri hattı:**
  - Oturum bazında test, kalibrasyon ve eğitim ayrımı; her kayıt için lisans kanıtı ve SHA-256.
  - Otomatik konuşma taraması.
  - FSD50K ve Kielce arşivlerinden yalnız gereken klipleri alan uzaktan zip okuyucu.
  - Konuşmayı kayıt yerine 10 saniyelik parça düzeyinde ayıklayan veri hazırlığı.
  - Yalnız eğitimde kullanılan ek negatif paketleri.
- **Hızlandırıcı:**
  - SE bloklarındaki doğrusal katmanları 1×1 evrişime çeviren ONNX dönüşümü; 161 düğümün tamamı tek alt grafikte C7x/MMA'da.
  - Kartta TIDL katman profili: darboğazın son bloklardaki 5×5 depthwise evrişimler olduğu ölçüldü.
  - 8 bit, karışık hassasiyet ve eksen takası denemeleri, önceden yazılmış kabul kuralıyla ([`derleme/deneyler/`](derleme/deneyler/README.md)).
  - Log-mel'de çıktısı bit bit aynı %30 hızlanma.
- **Ölçüm:** Oturum düzeyinde bootstrap güven aralığı, kesintisiz negatif akışta saatlik yanlış alarm, iki temiz klondan tekrarlanan jüri provası ([kart çıktıları](docs/kart_olcumu_20261220/README.md)).
- **Ayar ve değerlendirme araçları:**
  - Kartta kalibrasyonla eşik ve gecikme seçimi.
  - Kaynak ve ses kategorisi bazında klip değerlendirmesi.
  - Canlı arayüz ve jüri provası araçları.

## Kullanılan yapay zekâ araçları

- **Anthropic Claude (Claude Code):** kod yazımı, veri ve lisans denetimi, model eğitimi, TIDL derlemesi, kart üzerindeki ölçümler ve belgeler.
- **OpenAI Codex:** depo incelemesi, plan, test paketi denetim araçları ve kart provaları.

Bütün sayılar kartta üretilen çıktı dosyalarından alındı. Son kontrol ekip tarafından yapılacak.

## Takım ve lisans

- **Takım** EdgeAIProMax (T3 başvuru sistemindeki kayıt adı). Proje adı ve takım klasörü: KnowlEdge, `takimlar/knowledge`.
- **Takım Kaptanı** [yunuseozcelik](https://github.com/yunuseozcelik)
- **Üyeler** [yunuseozcelik](https://github.com/yunuseozcelik), [RdvnUmt](https://github.com/RdvnUmt)
- **Danışman** Yok
- **Lisans** [MIT](LICENSE). Veri kaynakları ve test klibi atıfları için [eğitim kaydına](training/README.md) ve [`docs/atiflar.csv`](docs/atiflar.csv) dosyasına bakın.
- **Üçüncü taraf bileşenler**

  | Ad | Kullanım | Lisans |
  |---|---|---|
  | [EfficientAT](https://github.com/fschmid56/EfficientAT) (kod ve aynı deponun GitHub sürümlerinde yayımlanan AudioSet ön eğitimli mn10 ağırlıkları; `training/efficientat/LICENSE`) | model | MIT |
  | ITU ARIS, DJI Flip, DDL Surrey, Kielce UAV, DroneNoise | eğitim, kalibrasyon ve test klipleri | CC BY 4.0 |
  | [FSD50K](https://doi.org/10.5281/zenodo.4060432) (klip başına) | eğitim negatifi, kalibrasyon ve test klipleri | CC0 1.0, CC BY 3.0 |
  | [Svanström drone detection dataset](https://doi.org/10.5281/zenodo.5500576) | yalnız test klipleri | CC0 1.0 |
  | [Freesound](https://freesound.org) klipleri ([yazar ve lisans listesi](training/freesound_v6.csv)) | eğitim ve kalibrasyon (repoda yok) | CC0 1.0, CC BY 3.0, CC BY 4.0 |
  | MUSAN noise, RWTH rüzgâr gürültüsü | yalnız eğitim negatifi (repoda yok) | CC BY 4.0, MIT |
  | NumPy | log-mel, kartta | BSD-3 |
  | ONNX Runtime (TI TIDL sağlayıcısıyla) | çıkarım, kartta | MIT |
  | TI edgeai-tidl-tools 11_00_06_00 | hızlandırıcı derlemesi | TI lisans koşulları |
  | PyTorch, torchaudio, torchvision, scikit-learn, SciPy, onnx, onnxsim | eğitim ve dönüşüm (kartta değil) | BSD / MIT / Apache-2.0 |
