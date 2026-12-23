# Jüri test paketi

**17 Aralık · v3 paketi: 410 klip, insan dinlemesi bekliyor.** `ornekler/` altında 176 `drone`, 234 `drone_yok` klip var. Hepsi 10 saniye, 16 kHz, mono, 16 bit. `paket_kontrol.py` 0 hata verdi.

| Kaynak | drone | drone_yok | Eğitimle ilişkisi | Lisans |
|---|---:|---:|---|---|
| DJI Flip (`flip16_ccby`) | 32 | 29 | aynı saha, farklı gün | CC BY 4.0 |
| ITU ARIS (`itu_aris_ccby`) | 25 | 6 | aynı saha, farklı zaman | CC BY 4.0 |
| DDL Surrey (`ddl_surrey_ccby`) | 19 | 0 | aynı set, farklı uçuş | CC BY 4.0 |
| Kielce Łapalice (`kielce_ccby`) | 62 | 0 | saha ve dört drone eğitimde yok | CC BY 4.0 |
| DroneNoise DJI Mini 3 Pro (`dronenoise_ccby`) | 10 | 0 | drone tipi eğitimde yok | CC BY 4.0 |
| Svanström (`svanstrom_cc0`) | 28 | 46 | eğitimde hiç yok | CC0 1.0 |
| FSD50K eval (`fsd50k`) | 0 | 153 | kayıtçılar eğitimde yok | CC0 1.0 / CC BY 3.0 |
| **Toplam** | **176** | **234** | | |

FSD50K klipleri altı gündelik ses grubuna ayrılır: `motor_makine` 38, `tasit` 40, `doga_hava` 31, `ev_gundelik` 16, `uyari_muzik` 15, `insan_hareket` 13. Jüri çıktısında her grubun yanlış alarm oranı `alarm_orani_<grup>` olarak ayrı raporlanır.

İlk 185 klip 17 Aralık gecesi, 217 klip sabahı, 10 DroneNoise klibi öğlen eklendi (yalnız askıda kayıtlar; geçiş kesitleri 10 saniyeden kısa). Öğleden sonra iki FSD50K fan klibi çıkarıldı: özgün sesleri Flip ekibi tarafından hoparlörden çalınıp yeniden kaydedilmiş ve o kayıtlar eğitimde. Çıkarma kaynak örtüşmesine göre yapıldı; iki klip de modelce doğru sınıflanmıştı.

**Yeniden üretim.** Paket aşamalı seçildiği için `test_seti_olustur.py` tek komutla aynı paketi üretmez. `python training/test_seti_yeniden.py` her klibi `docs/atiflar.csv`'deki özgün kayıt ve başlangıç saniyesinden yeniden yazar ve mevcut WAV'la karşılaştırır. 410 klibin hepsi bayt bayt aynı üretildi. Yeni klipler `oturumlar.csv`'deki yeni test oturumlarından, yalnız bu oturumlarla `test_seti_olustur.py` çalıştırılarak üretildi. Kielce için 31 temiz oturumdan ikişer, FSD50K için grup başına en çok 40 klip alındı. İlk 185 klip değişmedi.

Klip başına kaynak, özgün kayıt, başlangıç saniyesi ve lisans [`../docs/atiflar.csv`](../docs/atiflar.csv) içinde. Freesound klipleri FSD50K aracılığıyla gelir; her biri için yazar, başlık, adres ve lisans atıf tablosunda.

**İlk 185 klip nasıl seçildi?** `oturumlar.csv` içinde `test` atanmış yerel kayıtlardan 207 aday klip üretildi (`test_seti_olustur.py`). Model sonucuna bakılmadan iki otomatik konuşma kontrolü uygulandı:

1. AudioSet ön eğitimli mn10 ile konuşma sınıfları (Speech, Male/Female/Child speech, Conversation, Narration) 10 saniyelik parçalarda puanlandı.
2. Klibin kendi puanı 0,30'u veya klibin alındığı özgün kaydın herhangi bir parçası 0,50'yi geçtiyse klip çıkarıldı.

Bu kuralla 22 klip elendi: Flip 2 Temmuz şehir uçuşları, 22 Mayıs'ın bazı kayıtları, kampüs döner kavşağı ve rüzgâr kayıtları, bir ITU ve üç Svanström klibi. İkinci görüş için işaretli parçalar Whisper ile yazıya döküldü. Flip 1 Temmuz eğitim kayıtlarında ve bir ITU ortam kaydında anlaşılır İngilizce konuşma çıktı. Aynı kural bu yüzden eğitim ve kalibrasyon kayıtlarına da uygulandı.

**Konuşma kontrolü (yeni klipler).** Kielce kayıtlarında operatörlerin konum söylediği konuşma olduğu için yalnız bütün parçaları 0,30'un altında kalan 31 kayıt kullanıldı. FSD50K test kliplerinde de eşik 0,30.

**Açık iş:** 410 klip henüz kulakla dinlenmedi. Dinleme sayfası ve karar listesi ekip bilgisayarında, yayımlanmayan çalışma alanında duruyor. Dinlemede çıkarılan klip olursa paketi aşağıdaki yayın adımıyla yeniden üretin ve jüri koşusunu tekrarlayın. Model ve eşik bu set görülmeden sabitlendi. Dinlemeden sonra da teste bakarak değiştirilmemeli.

## 17 Aralık · İnceleme ve paylaşım paketi

Takım klasöründe, eğitim makinesindeki aynı `VERI_DIZINI` ile çalışın. Test ataması bulunan ham kayıtlar gereklidir. Bu yol aşağıdaki basit önizlemeye dinleme ve atıf adımını ekler.

```bash
D=$(mktemp -d) && echo "$D" &&
python training/test_seti_olustur.py --hedef "$D/aday" --inceleme "$D/dinle.csv" --yaz
```

Dinlemeyi kolaylaştırmak için aday klasörünün yanına çevrimdışı bir sayfa üretin.

```bash
python training/dinleme_sayfasi.py "$D/aday" "$D/dinle.csv" "$D/inceleme.html"
```

Tarayıcıda `inceleme.html` dosyasını açıp sesleri sırayla inceleyin. Dinlenmeyen veya ileri sarılan parçalar kabul için açılmaz. “Kararları CSV indir” çıktısını `$D/kararlar.csv` konumuna alın. Aşağıdaki komutta kararların işlendiği CSV'yi kullanın. Tarayıcının dosya erişimi kısıtlıysa doğrudan sesleri ve CSV'yi açın.

CSV'yi UTF-8 ve virgül ayracıyla koruyun. Her klibi dinleyin. Özellikle Flip 2 Temmuz ve ITU konuşma kontrolünü kaydedin. Kabul edilenlerde `dinlendi=evet`, `karar=kabul` ve `kanit` alanına izin kaynağını yazın. Diğerlerinde `karar=ret` kullanın. Boş karar paylaşımı durdurur.

```bash
python training/yayin_paketi.py "$D/aday" "$D/kararlar.csv" "$D/yayin" &&
python training/paket_kontrol.py --hedef "$D/yayin/test-seti"
```

Yalnız başarılı çıktıyı aktarın. `yayin/test-seti` verilerini ve varsa `yayin/docs/freesound_atif.csv` dosyasını teslim kopyasına alın. Freesound eşlemesi özgün `freesound/<alt_tur>/liste.csv` ve ID ile adlandırılmış WAV'ları gerektirir. Tekil eşleşme yoksa otomatik atıf yapılamaz. Genel atıf tablosuna eser adını, orijinal kimliği ve varsa diğer zorunlu bildirimleri ayrıca ekleyin. Ham dosya isimlerini içeren dinleme listesini özel tutun.

## Eğitim bilgisayarında üretim

Komutlar `takimlar/knowledge` dizininden Bash ile çalışır. `VERI_DIZINI`, `kayitlar` klasörünün üst dizinidir. Varsayılan olarak deponun yanındaki `data` kullanılır. Önce mevcut veriyi bulun.

```bash
python -c "import sys; sys.path.insert(0,'training'); import kayitlar as k; print(k.KAYIT_DIZINI, k.KAYIT_DIZINI.exists())"
python training/test_seti_olustur.py
```

Önizleme boşsa `oturumlar.csv` ile gerçek kayıtların sınıf ve oturum adlarını karşılaştırın. Kırpılmış veya 10 saniyeden kısa kaynaklardan geçerli parça çıkmayabilir. Her iki sınıfta örnek görmeden yazma adımına geçmeyin.

```bash
aday=$(mktemp -d) && echo "$aday" &&
python training/test_seti_olustur.py --hedef "$aday" --yaz &&
python training/paket_kontrol.py --hedef "$aday"
```

**Dikkat** — Üretici hedefteki mevcut `ornekler/` klasörünü yeniden oluşturur. Her denemede yeni geçici dizin kullanın. Kabul edilen sürümün aşağıdaki üç öğesini takımın `test-seti/` dizinine aktarın. Mevcut README'yi koruyun ve önceki sürümlerden artakalan klip bırakmayın.

```text
test-seti/
├── siniflar.txt      drone_yok ve drone, bu sırayla
├── bilgi.csv         dosya,sinif,alt_tur,oturum,mesafe_m,ortam,kaynak,sure_sn
└── ornekler/
    ├── drone/
    └── drone_yok/
```

```bash
python training/paket_kontrol.py
git status --short --untracked-files=all -- test-seti
```

Araç, iki sınıfı, CSV eşleşmesini, oturum kaynağını, `test` atamasını, 10 s mono 16 bit 16 kHz biçimini ve aynı PCM içeriğini denetler. Etiket doğruluğunu, yakın kopyaları, eğitimle örtüşmeyi veya kullanım iznini otomatik doğrulamaz.

Flip ve ITU kliplerinin dinleme kararlarını ve [klip başına atıf tablosunu](../docs/atiflar.csv) yayın öncesinde doğrulayın.

## Yayın öncesi elle kontrol

1. Özgün kaydı, bölüm başlangıcını ve lisansı [atıf tablosuna](../docs/README.md) bağlayın. Özgün WAV adı ve başlangıç zamanı `--inceleme` ile oluşturulan özel CSV içindedir. Freesound yazarını geri bulamıyorsanız klibi yayımlamayın.
2. ITU test aralıkları aynı saha ve mikrofonu eğitimle paylaşabilir. Önceki dış deneylerde incelenmiş kaynakları raporlayın. Test ile eğitim arasında aynı özgün kaydın kopyalarını, farklı kanallarını ve çakışan kesitlerini kontrol edin.
3. Sesleri dinleyin. Kişisel bilgi veya izin belirsizliği olan parçaları model sonucunu görmeden ayırın. Dönüştürme, kanal seçimi ve bölme işlemlerini belirtin.
4. Temiz klonda kontrolü yineleyin. Repo kontrolü klasörün boş olmadığını görse bile gerçek WAV ve iki sınıf için ek denetim gerekir.

## Kaynak envanteri

Önceki ekip kayıtlarındaki lisans beyanları aşağıdadır. Yayımdan önce her özgün kaynakta doğrulayın. Surrey ve Flip dahil altı kaynağın ataması var. Gerçek paket dağılımını üretimden sonra sayın.

| kaynak | Veri seti | Lisans | Atıf |
|---|---|---|---|
| `itu_aris_ccby` | ITU ARIS Lab. Acoustic Drone Dataset v1.0.0 | CC BY 4.0 | Muhaciroglu, I. M. ve Akgul, T. (2026), doi:10.5281/zenodo.22682339 |
| `kielce_ccby` | Dataset of acoustic signals of UAVs and speech obtained in external environmental conditions | CC BY 4.0 | Mięsikowska, M. (2023), doi:10.5281/zenodo.15190811 |
| `svanstrom_cc0` | Drone detection dataset (audio) | CC0 1.0 | Svanström, F., Alonso-Fernandez, F., Englund, C. (2021), doi:10.5281/zenodo.5500576 |
| `ddl_surrey_ccby` | DDL: Dataset and baseline methods for drone detection and localization using sound (MLSP_2022_Real_Data) | CC BY 4.0 | Safavi, S., Safavi, M. A., Cook, B., Wang, W. (2022), doi:10.5281/zenodo.6459183 |
| `flip16_ccby` | A 16-Channel Acoustic Dataset for Passive Ground-Based Monitoring of Small Drones v1.1.0 (tek kanal; yeniden kayıtların kaynakları FSD50K CC0) | CC BY 4.0 | Wang, H., Chen, P., Chen, Z., Liu, Y. (2026), doi:10.5281/zenodo.23613504 |
| `fsd50k` | FSD50K eval klipleri (Freesound) | klip başına CC0 1.0 / CC BY 3.0 | Fonseca vd. (2022), doi:10.5281/zenodo.4060432; klip başına yazar, başlık ve adres `../docs/atiflar.csv` içinde |
| `dronenoise_ccby` | DroneNoise Database (Edzell) | CC BY 4.0 | Ramos-Romero, Green, Asensio, Torija (Salford), doi:10.17866/rd.salford.22133411.v3 |
