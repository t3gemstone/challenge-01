# Sıfır Atık Asistanı

T3 Gemstone O1 üzerinde, kameraya gösterilen atığı (plastik, cam, metal, kâğıt, organik) internet ve bulut olmadan tanıyıp doğru geri dönüşüm bölmesini seçen uç yapay zekâ sistemi.

> Bu repo, takım danışmanının GitHub hesabından (**Samorai1491**) paylaşılmaktadır. Takım kaptanı: **interdefacer1337**.

## Problem ve kullanım senaryosu

Geri dönüşüm kutularına yanlış atılan atıklar, ayrıştırılmış atığın tamamını kirletebilir ve geri kazanımı düşürür. Okul, kantin ve atölye gibi alanlarda kullanıcının "bu hangi kutuya gider?" sorusuna anında yanıt veren bir sistem, Sıfır Atık uygulamasını kolaylaştırır. Sistem atığı tanır, Sıfır Atık Yönetmeliği renklerine göre bölmeyi gösterir (kâğıt mavi, plastik sarı, cam yeşil, metal gri, organik kahverengi) ve isteğe bağlı bir servo ile yönlendirici oluğu o bölmeye çevirir.

Çözüm neden uçta (kart üzerinde) çalışıyor:

- **Gizlilik ve bağımsızlık:** Kamera görüntüsü kartın dışına çıkmaz; internet ya da bulut aboneliği gerekmez.
- **Gecikme:** Karar milisaniyeler içinde verilir; bulut gidiş-dönüşü yoktur.
- **Maliyet ve enerji:** Tek kart, düşük güçte, atık kutusunun içinde sürekli çalışabilir.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (T3 Gemstone OS Minimal v2026.1, t3-gem-o1-edgeai 11.0)
- **Kamera:** Piranha Tarantula P USB kamera (UVC 1.00, "Proxima USB2.0 Camera", USB kimliği 0ac8:3610), kartın USB 2.0 girişine bağlı; 1280×720 YUYV, GStreamer `v4l2src` ile okunur. Kamera tepsiye yukarıdan bakar; düz, tek renk zemin ve sabit oda ışığı kullanılır. Referans imajda `uvcvideo` çekirdek modülü bulunmadığından modül, T3'ün çekirdek kaynağından (`t3gemstone/linux`, 6.12.24-ti) çapraz derlenip karta yüklenmiştir. Kamera yalnızca canlı uygulama ve veri toplama için gereklidir; `degerlendir.sh` kamera kullanmaz.
- **Eyleyici (isteğe bağlı):** Servo motor, tek bir yönlendirici oluğu doğru bölmeye çevirir. Servo doğrudan kartın PWM pininden (`--servo`) ya da ESP32/ESP8266 üzerinden yerel Wi-Fi ile (`--esp`, `src/esp/`) sürülür. Yapay zekâ çıkarımının tamamı kartta yapılır; ESP yalnızca gelen komutla servoyu döndürür.
- **Mekanik tasarım:** Kartı, kamerayı, servoyu ve beş renkli bölmeyi taşıyan ayırıcı makinenin 3D baskıya hazır tasarımı (17 parça, 428 × 454 × 522 mm, her parça 180 mm tablaya sığar, destek gerektirmez) ve montaj şeması `docs/` altındadır: [montaj şeması](docs/Sifir_Atik_Montaj_Semasi.pdf), [STL dosyaları](docs/Sifir_Atik_3D_Baski.zip). Ölçüler kartın resmî STEP modelinden (`t3gemstone/hardware`) alınmıştır. Makine henüz basılmamıştır; demo videosu baskısız düzenekle çekilmiştir.

![Mekanik tasarım](docs/mekanik_tasarim.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek adım yok. requirements.txt (Pillow, PyYAML) olcum/calistir.py tarafından kurulur.
# Model dosyaları repodadır:
#   model/omurga/              RegNetX-200MF, TI Model Zoo'dan SDK 11.0 için derlenmiş ONNX + TIDL artefaktları
#   model/siniflandirici.npz   bu proje için eğitilmiş sınıflandırıcı

# Uygulamayı çalıştırma (root: TIDL hızlandırıcısı için gerekli)
sudo su
source /opt/t3-edgeai-env
cd takimlar/sifir-atik
python3 src/canli.py                    # USB kamerayla canlı sınıflandırma; tarayıcıda http://<kart-ip>:8080
python3 src/canli.py --servo pwmchip0/0 # aynısı, servo kartın PWM pininde
python3 src/fotograf_isle.py --cek      # Enter ile tek tek fotoğraf çekip sınıflandırma

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim sifir-atik
```

Modeli yeniden üretmek için (kartta, root):

```bash
bash model/hazirla.sh                     # TI Model Zoo'dan omurgayı model/omurga/ altına kopyalar
bash veri_oturumu.sh egitim               # USB kamerayla sınıf sınıf eğitim fotoğrafları (veri/egitim/)
bash veri_oturumu.sh test                 # yeni nesnelerle test fotoğrafları (test-seti/goruntuler/)
python3 training/ozellik_cikar.py         # omurga özellikleri (TIDL) -> training/ozellikler.npz
python3 training/egit.py                  # sınıflandırıcı -> model/siniflandirici.npz
```

`training/trashnet_ekle.py` TrashNet denemesini yeniden üretmek içindir (`--sil` ile geri alınır); son model TrashNet kullanmaz.

`training/ozellikler.npz` repodadır; `python3 training/egit.py` komutu fotoğraflar olmadan da sınıflandırıcıyı birebir yeniden üretir (sabit tohum).

## Model

- **Mimari:** İki aşamalı. (1) Omurga: RegNetX-200MF (TI Model Zoo `ONR-CL-6360-regNetx-200mf`, ImageNet ön eğitimli, giriş 224×224, 8 bit TIDL); (2) bu projede eğitilen softmax (çok sınıflı lojistik) regresyon sınıflandırıcısı (1000 → 6). Kameranın 1280×720 görüntüsünün kısa kenarı 256 piksele ölçeklenir ve ortadaki 224×224 alan sınıflandırılır.
- **Model biçimi:** ONNX + TIDL artefaktları (omurga), NumPy `.npz` (sınıflandırıcı)
- **Model dosyaları:** `model/omurga/` ve `model/siniflandirici.npz` (repoda)
- **Görev türü:** Görüntü sınıflandırma (6 sınıf: plastik, cam, metal, kagit, organik, bos)
- **Başarım metriği ve gerekçesi:** Macro-F1. Yanlış kutuya atılan her atık türünün maliyeti benzerdir ve sınıflardaki örnek sayıları eşit değildir; macro-F1 her sınıfa eşit ağırlık verir, az örnekli sınıftaki hatayı gizlemez. Ek olarak doğruluk, sınıf başına F1, FPS ve gecikme raporlanır.
- **Eğitim verisi:** Takımın kartın USB kamerasıyla, yarışma süresince çektiği 810 fotoğraf (plastik 140, cam 140, metal 140, kagit 200, organik 110, bos 80), 1280×720 JPEG, klasör adıyla etiketli; ev ve okul atıkları (şişe, kutu, kâğıt, karton, meyve kabuğu vb.), insan görüntüsü içermez. Veri artırma: yatay ayna ve parlaklık değişimi (her fotoğraftan 3 örnek). Ham fotoğraflar repoya konmamıştır; çıkarılan özellikler `training/ozellikler.npz` içindedir. Nesne çeşitliliğini artırmak için TrashNet veri setinden 400 fotoğraf eklenerek de eğitim denendi (`training/trashnet_ekle.py`); test setinde başarımı düşürdüğü için son modelde kullanılmadı (bkz. Sonuçlar).
- **Test verisi:** `test-seti/` – 205 görüntü (plastik, cam, metal, kagit ve organik için 35'er, bos için 30), sınıflandırma biçimi (`siniflar.txt` + `goruntuler/<sinif>/`). Her atık sınıfında 5–7 farklı nesne, nesne başına yaklaşık 5 fotoğraf (her çekimde nesnenin yeri ve yönü değiştirildi); boş tepside 30 fotoğraf. Takımın kendi kamerasıyla, eğitimden ayrı bir oturumda ve **eğitimde hiç kullanılmamış nesnelerle** çekilmiştir; TrashNet fotoğrafı içermez.
- **Eğitim süreci:** Omurga dondurulmuştur (ince ayar yok). Sınıflandırıcı NumPy ile, sınıf dengeli ağırlıklı softmax regresyonu olarak Adam ile eğitilir; L2 katsayısı, aynı fotoğrafın artırılmış kopyaları aynı katta kalacak şekilde gruplu 5 katlı çapraz doğrulamayla seçilir (`training/egit.py`, rapor: `training/egitim_raporu.json`). Özellik çıkarma kartta TIDL ile birkaç dakika, eğitim CPU'da birkaç saniye sürer.
- **Hızlandırıcıya derleme:** Omurga, TI tarafından SDK 11.0 için derlenmiş hazır TIDL artefaktlarıyla kullanılır (AM67A kendi modelini kartta derleyemez; sürüm uyumsuzluğu riskini ortadan kaldırmak için resmî artefaktlar tercih edildi).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Hızlandırıcıda (C7x DSP + MMA, `TIDLExecutionProvider`): RegNetX-200MF omurgasının tamamı – 1 alt grafik, 103 düğümün 103'ü. CPU'da (Cortex-A53): görüntü okuma, ölçekleme ve kırpma (Pillow), özellik standartlaştırma ve softmax sınıflandırıcı (NumPy); canlı uygulamada ayrıca son karelerin oylaması.
- **Hazır model kullanıldıysa:** TI Edge AI Model Zoo – RegNetX-200MF (`ONR-CL-6360-regNetx-200mf`); lisans bilgisi "Takım ve lisans" bölümündedir.

## Sonuçlar

`sudo python3 olcum/calistir.py --takim sifir-atik` ile `test-seti/` üzerinde (205 görüntü; `sonuc.json`):

| | Değer |
|---|---|
| Macro-F1 | **0,5199** |
| Doğruluk | 0,5659 |
| FPS | 22,08 |
| Gecikme ortalama / p95 (ms) | 45,3 / 45,8 |

Sınıf başına F1: plastik 0,37 · cam 0,64 · metal 0,72 · kagit 0,55 · organik 0,06 · bos 0,79.

Hızlandırıcılı ve yalnız CPU karşılaştırması (`sonuc.json` → `ek_metrikler`, CPU ölçümü 100 görüntülük alt kümede): omurga çıkarımı TIDL ile ortalama **6,26 ms**, yalnız CPU ile **70,89 ms** → **11,3 kat** hızlanma; görüntü okuma ve ön işleme dahil uçtan uca **2,4 kat**. Hızlandırıcı kullanıldığında uçtan uca gecikmenin çoğu CPU'daki JPEG çözme ve ölçeklemeden gelir. Macro-F1 TIDL'de 0,5199, CPU alt kümesinde 0,5068; fark, sınıflandırıcının 8 bit TIDL özellikleriyle eğitilmesinden, CPU'da ise kayan noktalı modelin kullanılmasından ve CPU ölçümünün daha küçük bir alt kümede yapılmasından kaynaklanır.

**Model seçimi ve test setinin yenilenmesi:** Eğitim verisinin üç seçeneği, ilk test setinde karşılaştırıldı:

| Eğitim verisi | İlk test setinde macro-F1 | Plastik F1 | Cam F1 |
|---|---|---|---|
| İlk 390 kendi fotoğrafımız | 0,8635 | 0,44 | 0,74 |
| 810 kendi fotoğrafımız + 400 TrashNet | 0,8250 | 0,25 | 0,70 |
| **810 kendi fotoğrafımız (seçilen model)** | **0,9809** | **0,94** | **0,95** |

TrashNet fotoğrafları farklı kamera, ışık ve zeminle çekildiği için plastik sınıfını kötüleştirdi ve son modelde kullanılmadı. Model seçildikten sonra ilk test setinin her sınıfta tek bir nesneden oluştuğu ve bu yüzden başarımı olduğundan iyi gösterdiği fark edildi. Bu nedenle eğitimde hiç kullanılmamış çok sayıda nesneyle yeni bir test seti çekildi ve seçilen model **hiç değiştirilmeden** bu sette ölçüldü. Yukarıdaki tablo bu yeni test setine aittir; ilk setteki 0,98 ile aradaki fark, modelin hiç görmediği nesne türlerinde (özellikle organik ve plastik) hâlâ zorlandığını gösterir. Yeni test setindeki bazı nesneler (fındık, şişe kapağı, madeni para, salatalık dilimi gibi) tepside çok küçük kaldığı için zor örneklerdir; organik sınıfının düşük kalmasının başlıca nedeni budur. Bir sonraki adım, bu türlerden ve boyutlardan daha çok farklı nesneyle eğitim verisini büyütmektir.

## Demo videosu

**https://www.youtube.com/watch?v=F6zOPpzhmGo**

Video tek, kesintisiz ve kurgusuz canlı çalışmadır. Üstte kartın canlı önizleme ekranı (tahmin, güven, TIDL süresi ve sayaçlar), altta aynı anda telefonla çekilen düzenek yer alır; iki kayıt kesilmeden ve hızları değiştirilmeden senkronize edilip alt alta konmuştur (ses kaldırılmıştır). Tepsiye eğitimde hiç kullanılmamış atıklar konur: kâğıt peçete, armut, plastik parça, cam kavanoz ve metal bıçak.

Çalışma prensibini anlatan **simülasyon videosu** (gerçek çalışma değildir; canlı demo yukarıdaki bağlantıdadır): [docs/Sifir_Atik_Simulasyon.mp4](docs/Sifir_Atik_Simulasyon.mp4) – atığın tepsiye konmasından kamera, ön işleme, TIDL'deki omurga, sınıflandırıcı ve servo kararına kadar akışı ve beş renkli bölmeyi gösterir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): proje fikrinin değerlendirilmesi; kodun (veri toplama, özellik çıkarma, eğitim, değerlendirme, canlı uygulama, servo ve ESP kodu) taslağının yazılması; USB kamera sürücüsünün (`uvcvideo`) T3 çekirdeği için çapraz derlenmesi; mekanik tasarımın (CAD, STL) ve montaj şemasının hazırlanması; dokümantasyon. Kod kartta takım tarafından denenmiş, veriler takım tarafından toplanmış ve model kartta eğitilmiştir.

## Takım ve lisans

- **Takım:** sifir-atik
- **Takım Kaptanı:** interdefacer1337
- **Üyeler:** Üç lise öğrencisi; kimlik bilgileri T3KYS başvurusunda yer alır (repoda kişisel bilgi bulunmaz).
- **Danışman:** Var – mekatronik mühendisi ve mekatronik uzman öğretici; GitHub: Samorai1491 (repo bu hesaptan paylaşılır)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TI Edge AI Model Zoo, RegNetX-200MF (`ONR-CL-6360-regNetx-200mf`, ImageNet ön eğitimli) – Texas Instruments, github.com/TexasInstruments/edgeai-tensorlab (edgeai-modelzoo); TI manifestine göre BSD-3-Clause, MIT ve Apache-2.0 lisanslı bileşenler.
  - TrashNet veri seti – Gary Thung ve Mindy Yang, Stanford CS229 (2017), MIT lisansı; github.com/garythung/trashnet (dosya: huggingface.co/datasets/garythung/trashnet). Yalnızca bir eğitim denemesinde kullanıldı; son model ve test seti TrashNet içermez.
  - ONNX Runtime + TIDL (TI, referans ortamla gelir) · NumPy (BSD-3-Clause) · Pillow (MIT-CMU) · PyYAML (MIT) · GStreamer (LGPL, referans ortamla gelir).
  - `uvcvideo` çekirdek modülü – Linux çekirdeği (GPL-2.0); yalnızca kamera için karta kurulmuştur, repoya dahil değildir.
  - ESP32Servo / ESP8266 Arduino çekirdeği – yalnızca isteğe bağlı ESP kodu için; kendi lisansları.
  - Son modelin eğitim verisi ve test verisinin tamamı takım tarafından toplanmıştır.
