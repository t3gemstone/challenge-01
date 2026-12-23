# Canlı gösterim ve saha ölçümü

## O1'de ekran provası

Takım klasöründe `bash src/panel.sh /tam/yol/prova.wav` çalıştırın. Dosya verilmezse `~/demo/demo_itu_70s.wav` kullanılır. Bu kayıt kartta bulunur, teslim paketinde yer almaz. Oturum bitince özet ve çizelge görünür kalır. Enter ile yeniden oynatın, q ve Enter ile çıkın. Her oturumun ölçümleri, HTML raporu ve sistem günlükleri `kart_sonuclari/panel-*/` altında ayrı tutulur.

Zaman çizelgesi sesin başından itibaren ilerler. Mavi çizgi işlenen süreyi, mercan bloklar alarmları, kesikli çizgi kalan süreyi gösterir. Alt satır son alarm aralıklarını saniye cinsinden en yeniden başlayarak verir. Süresiz mikrofonda eksen birer dakika genişler. JSON dosyasındaki `alarm_araliklari_sn` her olay için ilk pozitif kararın ve onu izleyen ilk negatif kararın zamanını tutar. Oturum sonuna kadar açık kalan alarmın bitişi `null` olur. Alarmın açık olduğu toplam süre pozitif pencere sayısından hesaplanır.

## Kartta mikrofonla başlatma

Repo kökünde çalıştırın. Mikrofonu `arecord -l` ile bulun. Örnekteki `plughw:1,0` değerini kart ve cihaz numarasına göre değiştirin. Minimal imajda `arecord` için `alsa-utils` gerekir. Komut her koşu için ayrı bir dizin oluşturur.

```bash
cd takimlar/knowledge
D=$(mktemp -d /tmp/knowledge-XXXXXXXX)
echo "$D"
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/dinle.py --cihaz plughw:1,0 --arayuz --kayit "$1/akis.csv" --rapor "$1/ozet.json"' _ "$D"
# Ctrl+C ile çıkınca
python3 src/rapor.py "$D/akis.csv" "$D/ozet.json" "$D/rapor.html"
```

HTML tek dosyadır ve internet gerektirmez. Oturumdan sonra bir tarayıcıda açın. Grafiğe veya alarm başlangıcına dokunun. Kaydırıcıyla yarım saniyelik pencereler arasında gezebilirsiniz. Ham ses kaydedilmez. CSV'de sistem zamanı, JSON'da kaynak adı bulunur. HTML bunları içermez. Ölçüm dosyaları geçici dizindedir. Kartı kapatmadan önce saklamak istediğiniz raporları alın.

**20 Aralık'ta kullanılan kablosuz yaka mikrofonu.** Alıcı O1'in USB-C girişine takılınca `arecord -l` çıktısında `USB Composite Device` olarak görünür (Jieli, USB `3634:4155`). Tek kanal ve yalnız 48 kHz verir; `plughw:1,0` sesi 16 kHz'e çevirir. `gemstone` kullanıcısı `audio` grubunda olmadığı için `sudo` olmadan `arecord -l` kart bulamaz; `dinle.py` zaten `sudo` ile çalışır. Verici kapalıyken alıcı sayısal sıfır gönderir ve panel SİNYAL YOK gösterir. Vericinin gürültü engellemesini kendi düğmesinden kapatın. Alıcının otomatik kazancını karttan kapatın:

```bash
sudo amixer -c 1 cset name='Auto Gain Control' off
```

Bu ayar kart yeniden başlayınca ya da alıcı çıkarılıp takılınca varsayılana dönebilir. USB üzerinden yalnız ses seviyesi, sessize alma ve otomatik kazanç ayarlanabiliyor; gürültü engellemeye erişilemiyor.

**Repoyu karta Windows'tan kopyalarken.** `core.autocrlf=true` ile alınan kopyada `model/artifacts/*.txt` CRLF olursa TIDL oturumu açılırken süreç segmentation fault ile kapanır (20 Aralık'ta görüldü). `.gitattributes` bu dosyaları LF'ye sabitler. En güvenlisi repoyu kartta `git clone` ile almaktır.

### Panelde görünenler

- İlk 2 saniye karar penceresi dolar. Skor, son dört yarım saniyenin ortalamasıdır. Varsayılan alarm koşulu ortalamanın 0,90'ı geçmesidir. Skorun gerçek dünyadaki olasılık kalibrasyonu ölçülmedi.
- Zamanlar işlenen sesin başına göredir. **İşlem** yalnız bir pencerenin önişleme ve model süresidir. Ekrana ulaşma gecikmesini ayrıca ölçün.
- Sinyal uyarıları kazanç öncesi girişten hesaplanır. RMS −55 dBFS altı düşük, mutlak tepe 1/32768 altı sinyalsiz, örneklerin en az binde biri 0,999 veya üstü mutlak genlikteyse kırpılma riski gösterilir. Bunlar kurulum kontrolüne yönelik yaklaşık eşiklerdir.
- IPv4 rota göstergesi varsayılan rotayı beş saniyelik ses aralıklarıyla denetler. İnternet erişimi testi yapmaz. Gerçek arka uç ve mikrofon ya da dosya kaynağı ekranda ayrı görünür.
- Panel için 80×24 veya daha geniş, UTF-8 ve 256 renk destekli terminal önerilir. Dar ekranlarda sade görünüm devreye girer.

## Yanlış alarm deneyi

Drone bulunmadığı gözlemle doğrulanan her ortam için yeni bir dizin açın ve yukarıdaki `dinle.py` komutuna `--sure 3600 --drone-yok` ekleyin. Deney sırasında drone görülür veya duyulursa oturumu negatif olarak raporlamayın. Varsayılan jüri ayarlarını koruyun. Ortam, mikrofon modeli, giriş kazancı, süre ve kart sürümünü not edin.

Birbirini izleyen pozitif pencereler tek alarm sayılır. Alarm kapanıp açılırsa yeni bir olay başlar. Alarm süresi pozitif pencere sayısı × 0,5 saniyedir. Saatlik oran = alarm başlangıcı × 3600 / izlenen ses süresi. Ortam öğrenme süresi paydaya girmez. Oran yalnız `--drone-yok` beyanıyla hesaplanır. Sinyalsiz pencere, bildirilen tampon taşması, tamamlanmamış karar penceresi veya akış hatası varsa oran verilmez. Taşma sayacı yalnız sounddevice sürücüsünün bildirdiği kayıpları görür. ALSA kullanırken ayrıca terminal hatalarını kontrol edin.

Kısa oturumları tek başına uzun dönem performansı gibi sunmayın. Birden fazla geçerli oturumu toplarken toplam alarmı toplam saate bölün. Pozitif denemelerde drone sesinin başladığı anı ayrıca işaretleyip ilk uyarı süresini buna göre hesaplayın.

## 20 Aralık · Kablosuz mikrofonla canlı deneme

Fiziksel O1, model v6, TIDL, varsayılan karar (2 s / 0,90). `dinle.py --arayuz --cihaz plughw:1,0 --kayit`, tek kesintisiz oturum: 605 s, 1.210 pencere. Ses kaynağı gerçek bir drone değil; telefonun hoparlöründen çalınan drone videolarıydı ve verici hoparlöre yaklaşık 10–20 cm uzaktaydı. Ham ses kaydedilmedi. [Pencere kaydı](kart_olcumu_20261220/canli_mikrofon_akis.csv) yalnız olasılık, karar, seviye ve işlem süresini tutar; kartın saati yanlış olduğu için `zaman` sütunu yalnız göreli kullanılabilir.

| Bölüm (oturum saniyesi) | Verici gürültü engellemesi / alıcı otomatik kazancı | Alarm olayı | Alarmda geçen süre | En uzun kesintisiz alarm |
|---|---|---:|---:|---:|
| 0–16, sessiz bırakıldı | açık / açık | 0 | 0 s | — |
| yaklaşık 16–70, drone videosu | açık / açık | 9 | 16,5 s | 4,5 s |
| yaklaşık 200–490, drone videoları | kapalı / kapalı | 16 | 69,5 s | 13,0 s |

- **İşlem süresi:** pencere başına ortalama 28,1 ms, p95 28,9 ms, en çok 31,8 ms. Tampon taşması yok.
- **İlk bölüm:** Pencere olasılıkları çoğunlukla 0,85–0,96 olsa da arada 0,6'ya düşen tek tek pencereler 2 saniyelik ortalamayı eşiğin altına çekti; alarm 4,5 saniyeden uzun sürmedi. Gürültü engelleme açıkken giriş sessiz anlarda −70 dBFS'nin altına iniyordu.
- **İkinci bölüm:** İki ayar kapatıldıktan sonra sessiz anlardaki taban −50 ile −58 dBFS arasında kaldı. 8,5–13 saniyelik kesintisiz alarmlar oluştu; −45 dBFS civarındaki kısık bölümde de alarm verildi.
- **Sınırlar:** İki bölüm arasında ayarlarla birlikte ses seviyesi ve çalınan bölüm de değişti; fark yalnız ayarlara bağlanamaz. Drone sesinin başladığı ve bittiği anlar işaretlenmediği için yakalama oranı ve ilk uyarı süresi verilmiyor; bölüm sınırları olasılık izinden yaklaşık çıkarıldı. Aynı nedenle bu oturumdan yanlış alarm oranı hesaplanmadı. Gerçek ortamda saatlik yanlış alarm için `--drone-yok` ile ayrı oturum bekleniyor.

## 19 Aralık · Düşük seviye deneyi

Yerel CPU'da v3a ile **573 kalibrasyon klibi**. Güncel `oturumlar.csv` içinden FSD50K 363, Glasgow 144, ITU 35, DDL 31 adet tam 10 saniyelik bölüm kullanıldı. Bu deney 765 kliplik O1 eşik taramasından ayrıdır. Jüri test klipleri seçimde kullanılmadı. Ses dizisi SHA-256 değeri `2269a012ff650a702cd236da10f5198067595dbaeda9e21cb36f36a5f661be1b`.

| Giriş | Kazanç | Yakalanan / 204 | Yanlış alarm / 369 |
|---|---|---:|---:|
| Özgün | Kapalı | 201 | 2 |
| Özgün | Açık | 201 | 3 |
| −20 dB | Kapalı | 150 | 2 |
| −20 dB | Açık | 200 | 2 |

`--dusuk-seviye` seçeneği, her 0,5 saniyelik pencerenin tepesi −30 dBFS altındaysa en fazla +20 dB kazanç uygular. Sesin tamamı sayısal olarak kısıldı. Bu deney arka plan gürültüsü artışını, fiziksel uzaklığı veya farklı mikrofonları temsil etmez. Özgün seviyede bir ek yanlış alarm görüldüğü için seçenek **varsayılan olarak kapalı**. O1 ve mikrofonla doğrulama bekliyor. Jüri betiği bu seçeneği kullanmaz.

Takım klasöründe `python3 training/seviye_deneyi.py` komutu güncel oturum listesi ve yerel kaynak WAV'larını gerektirir. `VERI_DIZINI` altında `kayitlar/` bulunmalıdır. `OTURUM_DOSYASI` v3a listesine ayarlıysa deneyden önce `unset OTURUM_DOSYASI` çalıştırın. Ayrı olarak `python3 training/canli_testi.py -v` paketle gelen bir WAV ve CPU ile çalışır.
