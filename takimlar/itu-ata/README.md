# Kopmadan Önce: Kayıp Tahminiyle Kendini Ayarlayan Drone Video Bağlantısı

T3 Gemstone O1 üzerinde, kablosuz video bağlantısının birkaç saniye içinde kopacağını kendi topladığımız veriyle eğitilmiş bir modelle tahmin eden, kopma gelmeden video kalitesini düşürerek görüntünün donmasını önleyen ve düşük kademede gelen görüntüyü C7x/MMA hızlandırıcısında çalışan bir süper çözünürlük modeliyle büyüten uçtan uca drone video sistemi.

## Problem ve kullanım senaryosu

**Neden bu problemi seçtik:** Edge AI denince akla ilk görüntü işleme (nesne tespiti, sınıflandırma, segmentasyon) geliyor; bu alanda hazır modeller ve hazır veri setleri bol. Biz bilerek bu yoldan gitmedik ve görüntünün **kendisini değil, görüntüyü taşıyan bağlantıyı** akıllı hâle getirmeyi seçtik. Drone üzerindeki her görüntü işleme uygulaması, sonuçta yer istasyonuna sağlam bir görüntü ulaşmasına bağlıdır; bağlantı koptuğunda en iyi tespit modeli de işe yaramaz. Bu problem için hazır bir model ya da veri seti yoktu: veriyi iki kart arasında kendimiz topladık, etiketi ölçümden kendimiz tanımladık, modeli sıfırdan eğittik ve kartın video donanımıyla (ISP, ölçekleyici, üç H.264 kodlayıcı) bir kontrol döngüsüne bağladık.

Drone'dan yer istasyonuna canlı görüntü giden her sistemde aynı sorun yaşanır: drone uzaklaştığında, bir binanın ya da ağacın arkasına geçtiğinde kablosuz bağlantı zayıflar. Video yüksek bit hızında gönderilmeye devam ederse paketler kaybolur, görüntü donar ya da tamamen kopar. Klasik çözümler kaybı **gördükten sonra** tepki verir; o anda görüntü zaten bozulmuştur.

Kendi ölçümlerimizde WiFi bağlantısının kopuşu kademeli değil, ani oluyor: kayıp sayacı uzun süre %0 gösterirken bir anda %100'e çıkıyor (WiFi kaybı yeniden gönderimlerle sonuna kadar gizliyor). Yalnızca kayba bakan bir sistem bu yüzden hep geç kalır. Bu projede kopmayı **önceden** tahmin etmek için bağlantının son birkaç saniyesindeki davranışını (sinyal gücü ve eğilimi, gelen veri hızının hedefe oranı, jitter, küçük kayıplar) okuyan bir model eğittik. Model risk yükseldiğini gördüğünde yer istasyonu drone'a daha düşük bir kalite kademesine geçmesini söyler; görüntü düşük çözünürlükte de olsa akmaya devam eder. Bağlantı düzelince kalite kendiliğinden geri yükselir. Düşük kademede gelen 480x360 görüntüyü yer istasyonu, kartın C7x/MMA hızlandırıcısında çalışan ikinci bir model (süper çözünürlük, x2) ile 960x720'ye büyütür; amaç, bant genişliğinden yapılan tasarrufun görüntü kalitesine maliyetini azaltmaktır (model float hâlinde bicubic'ten iyidir; hızlandırıcıdaki 8 bit sürümün kalitesi şimdilik bicubic seviyesindedir, bkz. Sonuçlar).

**Neden uçta:** Karar döngüsünün tamamı (ölçüm → tahmin → kademe komutu) her saniye, internet ve sunucu olmadan iki kart arasında çalışır. Sahada (tarla, arama-kurtarma, afet bölgesi) internet yoktur; bağlantı kalitesini bulutta değerlendirmek, kopmakta olan bağlantının kendisine bağımlı olmak demektir. Görüntü tarafı da tamamen drone kartındaki donanım bloklarında işlenir (ISP, ölçekleyici, H.264 kodlayıcı), bu yüzden drone'un işlemcisi neredeyse boş kalır.

```
DRONE KARTI (src/hava.py)                                   YER İSTASYONU KARTI (src/yer.py)
IMX219 kamera (MIPI CSI)                                    UDP/RTP alım ──► ekran (kademe/risk yazılı)
                                                                 └► süper çözünürlük x2 (C7x/MMA, TIDL)
  └► ISP (VPAC, donanım)                                         │
      └► çoklu ölçekleyici (MSC, donanım), 3 çıkış               ▼ her saniye ölçüm
          ├ 1280x960 4000 kbps ─► H.264 (Wave5, donanım) ┐   RSSI (iki taraf), kayıp, jitter, kbps
          ├  640x480 1500 kbps ─► H.264 (Wave5, donanım) ├► seçici ═WiFi═►  │
          └  480x360  600 kbps ─► H.264 (Wave5, donanım) ┘     ▲            ▼
                                                               │      kayıp tahmin modeli → risk
                                                               └──── "KADEME n" ◄── karar
```

Üç kodlayıcı sürekli çalışır; seçici kademe değişimini bir sonraki anahtar karede (IDR) yapar ve RTP başlığını tek akış gibi yeniden yazar. Böylece kalite değişimi görüntüde donma ya da bozulma olmadan, yarım saniye içinde gerçekleşir.

## Donanım düzeneği

- **İki adet T3 Gemstone O1**: biri drone (hava) tarafı, biri yer istasyonu.
- **Kamera:** Sony IMX219 sensörlü kamera modülü, drone kartının MIPI CSI girişine (J11) 22 pinli şerit kabloyla bağlı. 1640x1232 sensör modu, 30 FPS, kartın kendi ISP'si (`tiovxisp`, T3'ün IMX219 DCC ayar dosyaları).
- **Kablosuz bağlantı:** İki kartın dahili WiFi modülleri (Fn-Link 6222B-SRC, RTL8822CS), J19 konnektörüne takılı kutudan çıkan anten; iki kart bir dizüstü bilgisayarın açtığı WiFi erişim noktasına bağlı (bilgisayar yalnızca erişim noktası; hiçbir hesaplama yapmaz).
- **Güç:** Yer istasyonu adaptörden, drone kartı adaptör ya da USB-C güç kaynağından.
- **Ekran:** Yer istasyonuna HDMI ile bağlı monitör.

Düzenek ve bağlantılar demo videosunun başında gösterilmektedir (bkz. "Demo videosu").

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek Python paketi gerekmez (Python 3 + numpy referans ortamda hazır).
# Canlı sistem için drone kartında bir kez kamera ve video komutları kurulur:
sudo bash takimlar/itu-ata/src/kurulum/kamera_kur_v3.sh
sudo bash takimlar/itu-ata/src/kurulum/video_kur.sh

# Uygulamayı çalıştırma (iki kart aynı WiFi ağında)
#   drone kartında:
sudo python3 takimlar/itu-ata/src/hava.py <YER_ISTASYONU_IP>
#   yer istasyonunda (1. terminal: ölçüm + yapay zekâ kararı + kayıt):
sudo python3 takimlar/itu-ata/src/yer.py <DRONE_IP> --ekransiz
#   yer istasyonunda (2. terminal: kademe/risk yazılı canlı görüntü):
bash takimlar/itu-ata/src/goruntu.sh
#   yer istasyonunda (2. terminal yerine): süper çözünürlük, solda bicubic / sağda model (C7x):
sudo python3 takimlar/itu-ata/src/yer.py <DRONE_IP> --sabit 2 --ekransiz   # 1. terminal
bash takimlar/itu-ata/src/sr_goster.sh                                     # 2. terminal
#   süper çözünürlük modelinin hızlandırıcı / CPU hız ölçümü:
sudo bash -c '. /opt/t3-edgeai-env; python3 takimlar/itu-ata/src/sr_olc.py'
#   karşılaştırma için eski elle yazılmış formülle: yer.py ... --eski
#   veri toplamak için kademe sabit:               yer.py ... --sabit 0 --etiket <senaryo>

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim itu-ata
```

`degerlendir.sh` canlı donanım gerektirmez: test setindeki kayıtları sahadaki gibi saniye saniye kayıp tahmin modeline verir, ardından süper çözünürlük modelini `test-seti/sr/` üzerinde (TIDL varsa C7x/MMA'da) çalıştırır ve `sonuc.json` yazar. Ana metrik kayıp tahmininin PR-AUC'si; süper çözünürlük sonuçları `ek_metrikler` altındadır (`sr_*`).

## Model

Sistemde iki model vardır: **(1) kayıp tahmin modeli** (ana model, yarışma metriği) ve **(2) süper çözünürlük modeli** (yer istasyonunda görüntü iyileştirme, C7x/MMA hızlandırıcısında). İkisi de takım tarafından eğitildi.

### 1. Kayıp tahmin modeli

- **Mimari:** Lojistik regresyon (14 girdi → 1 risk değeri). Her saniye son 5 saniyelik pencereden 14 özellik hesaplanır: sinyal gücü (iki taraftan kötüsü), 2 ve 4 saniyelik değişimi, son 4 saniyenin en kötüsü; o saniyenin ve son 3 saniyenin kayıp yüzdesi, son 5 saniyede kayıp olup olmadığı, hiç paket gelmeme durumu; jitter, ortalaması ve değişimi; gelen veri hızının hedef bit hızına oranı (verim) ve son 3 saniyedeki en düşüğü; o anki kademenin bit hızı. Özellik kodu (`src/kayip_model.py`) eğitimde ve sahada aynıdır. Kapasitesi yüksek bir model (16 nöronlu MLP) da denendi; kayıt bazlı çapraz doğrulamada daha iyi sonuç vermediği için (PR-AUC 0,694'e karşı 0,727) daha basit ve yorumlanabilir lojistik regresyon seçildi.
- **Model biçimi:** JSON (ölçekleme parametreleri + ağırlıklar, `model/model.json`); kart üzerinde saf Python ile çalışır. Aynı model ONNX olarak da dışa aktarıldı (`model/model.onnx`).
- **Model dosyaları:** `model/model.json`, `model/model.onnx`.
- **Görev türü:** Zaman serisi üzerinde ikili sınıflandırma / olay tahmini: "Önümüzdeki 2 saniye içinde paket kaybı %5'i aşacak mı?"
- **Başarım metriği ve gerekçesi:** Ana metrik **PR-AUC (ortalama kesinlik)**. Veride kötü saniyeler çok seyrek (%2–4); bu dengesizlikte doğruluk (accuracy) ve ROC-AUC iyimser sonuç verir, PR-AUC ise modelin seyrek olayları yanlış alarm üretmeden ne kadar iyi sıraladığını ölçer ve eşik seçiminden bağımsızdır. Sistemin sahadaki davranışını anlatan ek metrikler: kopma başlangıçlarının en az 1 ve en az 2 saniye önceden yakalanma oranı, dakikada yanlış alarm sayısı (gereksiz kalite düşürme), ROC-AUC ve tüm metriklerin ilk elle yazılmış formülle karşılaştırması.
- **Eğitim verisi:** Tamamen kendi topladığımız veri. 16–19 Aralık 2026 tarihlerinde iki kart arasında 68 kayıt alındı (önce telefon, sonra dizüstü bilgisayar erişim noktası üzerinden). Senaryolar: yakın/sabit, yavaşça uzaklaşma ve kopma sınırında gidip gelme, engel (metal dolap, kapı, duvar, antenin elle kapatılması), karışık hareket, otomatik mod. Her satır bir saniye: zaman, yer ve drone RSSI'si, alınan/kaybolan paket, kayıp yüzdesi, RFC 3550 jitter, kbps, istenen ve onaylanan kademe. **Etiket** ölçümden otomatik çıkarılır (elle etiketleme yok): sonraki 2 saniyeden birinde kayıp > %5 ise 1. **Temizleme:** hiç paket gelmemiş 35 kayıt (yanlış başlatılmış oturumlar), ilk günün 12 hata ayıklama oturumu ve 2 çok kısa kayıt atıldı; kayıtlarda yayın başlamadan önceki saniyeler ve 5 saniyeden uzun kopmaların devamı çıkarıldı (kopmanın ilk 5 saniyesi tutulur). Geçersiz RSSI okumaları (-256 dBm) yok sayılır. Kalan 19 kayıttan 12'si eğitime (3089 sn, 130 pozitif), 7'si teste ayrıldı. Veri seti paylaşılmamıştır.
- **Test verisi:** `test-seti/girdi/`: yer istasyonunun ham ölçüm kayıtları (7 CSV, modelin gördüğü tek şey); `test-seti/hedef/`: her saniye için doğru cevap (`zaman, parca, kotu_simdi, etiket`). 1877 saniye, 45 pozitif saniye, 9 kopma başlangıcı. Ayrım **kayıt bazlıdır**: bir oturumun saniyeleri hem eğitimde hem testte bulunmaz; her senaryodan en az bir kayıt teste ayrıldı ve hangi kayıtların ayrıldığı `training/test_kayitlari.txt`'de yazılıdır. Model test kayıtlarını eğitimde hiç görmedi; eşik de yalnızca eğitim verisindeki çapraz doğrulamayla seçildi.
- **Eğitim süreci:** Dizüstü bilgisayarda scikit-learn ile, birkaç saniye (`training/egit.py`). Eğitim kayıtları üzerinde kayıt bazlı çapraz doğrulama (her seferinde bir kayıt dışarıda) ile eski formül, lojistik regresyon ve MLP karşılaştırıldı. Sınıf dengesizliği için `class_weight="balanced"`. Karar eşiği çapraz doğrulamada dakikada en fazla ~1 yanlış alarm verecek şekilde seçildi ve sahada salınımı azaltmak için 0,1 yukarı kaydırıldı (0,66). Test seti `training/test_seti_hazirla.py` ile üretilir.
- **Hızlandırıcıya derleme:** Kayıp tahmin modeli derlenmedi (gerekçe bir sonraki maddede).
- **Hızlandırıcıda / CPU'da çalışan kısım:** **Süper çözünürlük modelinin tamamı C7x/MMA'da çalışır** (aşağıda 2. model). **Kayıp tahmin modelinin tamamı CPU'da (Cortex-A53) çalışır.** Model saniyede bir kez, 14 girdiyle ~15 çarpma-toplama yapar; bir çağrı mikrosaniyeler sürer ve işlemcinin binde birinden azını kullanır. Bu boyutta bir modeli C7x/MMA'ya göndermek, veri taşıma ve çağrı yükü nedeniyle hesaplamanın kendisinden uzun sürer; bu yüzden bilinçli olarak CPU'da tutuldu. **Sistemin yoğun hesaplama gerektiren kısmı ise tamamen kartın donanım hızlandırıcılarında çalışır:** kamera görüntüsünün ISP işlemesi (VPAC/VISS, `tiovxisp`), üç çözünürlüğe ölçekleme (MSC, `tiovxmultiscaler`) ve üç eş zamanlı H.264 kodlaması (Wave5 VPU, `v4l2h264enc`). Yer istasyonunda görüntü çözme ve gösterme CPU'dadır.
- **Hazır model kullanıldıysa:** Hazır model kullanılmadı; model kendi verimizle sıfırdan eğitildi.

### 2. Süper çözünürlük modeli (QuickSR x2)

- **Mimari:** 4 katmanlı küçük evrişimsel ağ (3→32→32→32→12 kanal, 3x3 evrişim + ReLU), girişin her rengini 4 kez kopyalayan sabit 1x1 atlama bağlantısı ve PixelShuffle (DepthToSpace) ile x2 büyütme. Giriş 480x360 (kademe 2), çıkış 960x720. Kare başına 3,95 GMAC.
- **Model biçimi:** ONNX (opset 13, sabit 1x3x360x480 giriş, `model/sr/quicksr_x2_360x480.onnx`) + TIDL artefaktları (`model/sr/artifacts/`, INT8).
- **Görev türü:** Görüntü süper çözünürlüğü (x2), sıkıştırma bozulmalarına karşı.
- **Başarım metriği:** PSNR (dB), bicubic büyütmeyle karşılaştırmalı; görüntü kalitesinde standart ve referansa göre nesnel ölçüt. Ek olarak modelin bicubic'ten iyi olduğu örnek oranı ve hızlandırıcıdaki gecikme.
- **Eğitim verisi:** DIV2K (800 yüksek çözünürlüklü eğitim görüntüsü; doğrulama için 100 görüntü). 128x128 rastgele kırpma, yatay çevirme ve 90° döndürme; düşük çözünürlüklü girdi bicubic ile yarıya küçültme ve %80 olasılıkla JPEG (kalite 30–95) sıkıştırması ile üretildi.
- **Test verisi:** `test-seti/sr/`: drone kameramızdan (IMX219) kademe 0 yayını sırasında yakalanmış 25 kare (laboratuvar, raflar, sandalyeler, ekran, klavye, kutu, el aletleri; bulanık, boş ve kişisel bilgi içeren kareler ayıklandı, yüz yoktur). Her örnek: 960x720 referans ve ondan üretilen 480x360 girdi (bicubic + JPEG kalite 50, kademe 2'nin düşük bit hızını taklit eder). Eğitim verisiyle (DIV2K) ortak görüntü yoktur. Üretim: `training/sr_test_seti_hazirla.py`.
- **Eğitim süreci:** Kaggle (T4 GPU), PyTorch; L1 kaybı, Adam, 100 epoch (lr 1e-3), ardından JPEG bozulmalı veriyle 25 epoch ince ayar (lr 1e-4). DIV2K doğrulamasında (JPEG kalite 60): model 28,71 dB, bicubic 28,13 dB. Not defteri: `training/sr/quicksr_egitim.ipynb`.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 (AM67A, kartın Edge AI 11.0 sürümüyle eşleşen), `TIDLCompilationProvider`, eğitim sonrası 8 bit kuantizasyon (PTQ; 17 kalibrasyon karesi, 5 yineleme), Google Colab'da. Teslim edilen sürüm tam 8 bit'tir; 16 bit ve karma (8+16 bit) derlemeler de denendi (aşağıda "Sonuçlar"). Not defteri: `training/sr/quicksr_tidl_derle.ipynb`. Derleme günlüğü: `docs/tidl/`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafiğinin **10 düğümünün 10'u tek bir TIDL alt grafiğinde C7x/MMA'da** çalışır (5 evrişim, ReLU'lar evrişime gömülü, toplama, DepthToSpace = Reshape/Transpose/Reshape); CPU'ya düşen katman yoktur. ARM'de yalnızca giriş görüntüsünün 0–1 aralığına çevrilmesi ve çıkışın 8 bit'e geri çevrilmesi kalır.
- **Hazır model kullanıldıysa:** Kullanılmadı; mimari ve ağırlıklar takım tarafından sıfırdan eğitildi.

## Sonuçlar

Jüri komutuyla (`sudo python3 olcum/calistir.py --takim itu-ata`) T3 Gemstone O1 üzerinde, `test-seti/` (eğitimde hiç kullanılmamış 7 kayıt, 1877 saniye), `sonuc.json`:

| | Değer |
|---|---|
| PR-AUC (2 sn içinde kayıp > %5 tahmini) | **0,836** |
| FPS (saniyedeki model çağrısı, Cortex-A53; sahada saniyede 1 çağrı yeterli) | 11 267 |
| Gecikme ortalama / p95 (ms, Cortex-A53) | 0,089 / 0,090 |

Eski elle yazılmış formülle (sistemin ilk sürümündeki kural) aynı test setinde karşılaştırma:

| Test seti (1877 sn, 9 kopma) | Eski formül | **Eğitilmiş model** |
|---|---|---|
| PR-AUC | 0,588 | **0,836** |
| ROC-AUC | 0,793 | **0,966** |
| Kopmayı en az 1 sn önce yakalama | 1/9 (%11) | **7/9 (%78)** |
| Kopmayı en az 2 sn önce yakalama | 1/9 (%11) | **5/9 (%56)** |
| Dakikada yanlış alarm (gereksiz kalite düşürme) | 6,4 | **0,49** |

**Süper çözünürlük hızı, T3 Gemstone O1 üzerinde** (480x360 → 960x720):

| | Kare başına süre (ort / p95) | Saniyede kare |
|---|---|---|
| **C7x/MMA (TIDL, INT8)**, `sr_olc.py`, 50 tekrar | **29,9 / 29,7 ms** | **33,5** |
| **C7x/MMA (TIDL, INT8)**, `degerlendir.sh`, 25 test karesi | **39,4 / 49,5 ms** | **25,4** |
| Cortex-A53 (CPU, float), `sr_olc.py` | 1109,0 / 1138,5 ms | 0,90 |

Hızlandırıcı CPU'dan **27–37 kat** hızlıdır; model canlı videoda ancak hızlandırıcı sayesinde kullanılabilir.

**Süper çözünürlük kalitesi** (`degerlendir.sh`, `test-seti/sr/`, kendi kameramızdan 25 kare, kartta ölçüldü):

| | PSNR (dB) | Bicubic'e göre |
|---|---|---|
| Bicubic büyütme | 35,75 | — |
| QuickSR x2, float (CPU) | 36,16 | **+0,42 dB** (25 karenin 25'inde daha iyi) |
| QuickSR x2, INT8 (C7x/MMA, teslim edilen) | 35,21 | −0,54 dB |

**Bulgu ve sınır:** Modelin kendisi bicubic'ten tutarlı biçimde iyidir, ancak eğitim sonrası 8 bit kuantizasyonda bu kazanç kaybolur. Model, büyütülmüş görüntüyü "kopyalanmış piksel + küçük düzeltme" olarak üretir; düzeltmeler çok ince olduğu için 8 bit hassasiyet bunları taşıyamaz ve araya kuantizasyon gürültüsü ekler (sentetik bir test görüntüsünde INT8–float farkı 40 dB iken gerçek kamera görüntülerinde kazancı silecek düzeydedir). Çözüm olarak iki derleme daha denendi: karma (gövde 8 bit, son katmanlar 16 bit) derleme bozuk çıktı verdi (9,7 dB), tam 16 bit derleme ise kartta kararlı çalışmadı. Bu yüzden teslimde hızlı ve kararlı 8 bit sürüm tutuldu ve kalite kaybı olduğu gibi raporlandı. Final aşaması için plan: modeli kuantizasyonu hesaba katarak yeniden eğitmek (QAT) ve 8 bit hassasiyete dayanıklı hâle getirmek. `degerlendir.sh` her iki değeri de yazar (`sr_psnr_model_db`: hızlandırıcıdaki INT8, `sr_psnr_model_float_cpu_db`: aynı modelin float hâli).

**Sonraki adımlar (final aşaması için):**
- **Süper çözünürlük kalitesi:** Modeli kuantizasyonu hesaba katarak yeniden eğitmek (QAT), böylece 8 bit hızlandırıcı sürümünde de float modelin kazancını korumak.
- **Tüm kademelerde süper çözünürlük:** Kademe 1 (640x480 → 1280x960) için de modeli derleyip yer istasyonunun gelen kademeye göre doğru modeli otomatik seçmesi; böylece hangi kademede olunursa olunsun görüntü yapay zekâ ile büyütülür.
- **Yer istasyonunda tam donanım hattı:** Görüntü çözmeyi kartın donanım çözücüsüne taşıyıp CPU'daki dönüşümleri azaltarak canlı süper çözünürlüğü model hızına (≈30 FPS) yaklaştırmak.
- **Daha güçlü kayıp tahmini:** Son 10 saniyelik ölçüm dizisine bakan küçük bir zaman serisi modeli (1D-CNN) ile kopmayı daha erken yakalamak; bu modeli de C7x/MMA'da çalıştırmak.

Eğitim kayıtları üzerinde kayıt bazlı çapraz doğrulamada (31 kopma) sonuçlar aynı yöndedir: PR-AUC eski formül 0,511, lojistik regresyon 0,727, MLP 0,694.

**Yorum ve sınırlar.** Modelin en güçlü ipucu, gelen veri hızının hedef bit hızına oranının düşmesidir: WiFi kopmadan hemen önce paketleri tekrar tekrar göndermeye başlar ve gelen veri azalır; kayıp sayacı bunu ancak bir saniye sonra gösterir. Uzaklaşma kaynaklı kopmalarda sinyal gücü zaten düşmeye başladığı için model 2 saniye önceden uyarabiliyor; metal dolap gibi ani engellerde ise çoğunlukla ancak 1 saniye önce fark edebiliyor.

**Canlı sistem.** Kartlar masadayken kademe 0'da (1280x960, 4 Mbit/s) sabit kalır. Drone kartı metal dolaba konup kapı kapatıldığında risk yükselir, sistem kademe 1–2'ye (640x480 / 480x360) iner ve görüntü akmaya devam eder; kart çıkarıldığında 5 saniyelik iyi bağlantının ardından kalite kademe kademe geri yükselir.

## Demo videosu

https://youtu.be/Ow1W_fZP-N4

Videoda iki kart, kamera ve yer istasyonu ekranı görünür. Ekranda canlı görüntünün üzerinde o anki kademe, modelin risk değeri ve kayıp yazar. Drone kartı metal dolaba konduğunda risk yükselir ve kalite düşer, kart çıkarıldığında geri yükselir. Bu sahne canlıdır, eğitim ve test verisinde yer almaz.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Kamera kurulumu, üç kademeli donanım kodlayıcılı video hattı, yer istasyonu ölçüm ve kontrol yazılımı, veri toplama, model eğitimi ve değerlendirme bu yarışma süresinde yapıldı.

## Kullanılan yapay zekâ araçları

Geliştirmede Claude (Anthropic) yapay zekâ asistanı kullanıldı: kartın kamera ve WiFi sürücüleriyle ilgili araştırma ve hata ayıklama, kurulum ve çalıştırma bash betiklerinin yazımında yardım alındı. Python kodunun (video hattı, ölçüm, eğitim ve değerlendirme) geliştirilmesi ve dokümantasyon, proje fikri ve tasarım kararları, donanım kurulumu, tüm veri toplama oturumları, kart üzerindeki testler ve hataların sahada bulunup düzeltilmesi takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** itu_ata
- **Takım Kaptanı:** gokalpgorduk
- **Üyeler:** gokalpgorduk,baho0307
- **Danışman:** yok (üniversite takımı)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** Üçüncü taraf model kullanılmadı. Süper çözünürlük eğitiminde DIV2K veri seti (Agustsson & Timofte, NTIRE 2017; akademik araştırma amaçlı kullanım), PyTorch (BSD-3-Clause); TIDL derlemesinde TI edgeai-tidl-tools (TI lisansı) ve ONNX Runtime (MIT). Kayıp tahmin modelinin eğitiminde scikit-learn (BSD-3-Clause) ve NumPy (BSD-3-Clause); kart üzerinde Python standart kütüphanesi, NumPy, GStreamer (LGPL) ve TI Edge AI SDK bileşenleri (`tiovxisp`, `tiovxmultiscaler`; TI lisansı) ile T3'ün IMX219 DCC ayar dosyaları; görüntüleme için FFmpeg/ffplay (LGPL/GPL).
