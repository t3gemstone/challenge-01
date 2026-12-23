# Eğitim ve model kaydı

> **19 Aralık · Teslim modeli v6.** `model/drone_mn10.onnx` aşağıdaki "v6" koşusunun son ağırlığından geliyor. v3a'nın verisine Freesound'dan elle seçilmiş, izni açık 58 drone kaydı (CC0 / CC BY) ve 7 zor negatif eklendi. Karar 2 s ortalama, eşik 0,90. Bu seçim ön kayıtlı kuraldan bilerek ayrılır; gerekçe ve iki modelin test sonuçları aşağıda. Önceki teslim modeli v3a'nın kaydı ve dosya özetleri ilgili bölümde korunuyor.

**Teslim modeli** · `v6_mn10`, son ağırlık (6.000. adım) · 16 bit TIDL · karar 2 s ortalama, eşik 0,90

| Dosya | SHA-256 |
|---|---|
| `model/drone_mn10.onnx` | `3c2f2fd8bf002dc9ca0d7fd6aad3407d8f8e6d31f55a1434f3fe63a12b90fc9a` |
| `model/artifacts/subgraph_0_tidl_net.bin` | `193d14f1576388b6c61aea01390340318202b2152070565500ffac5eeb0037e5` |
| `model/artifacts/subgraph_0_tidl_io_1.bin` | `36df252f7949b18c3cb3b1da06499f10c9b1d5e54e194415651c200b8d898299` |
| PyTorch ağırlığı `v6_mn10/son.pt` (repoda yok) | `6613aaa55f0679f13e7f2e9be58eafef73049d074bd74ee5c66b2d4e7973acf5` |
| İzinli paket `gece6-paket/kaynak.json` (repoda yok) | `adf6a0b4405fa69a406941d616638cbad76da9e4eb4dab1720a67c043dd8e7ba` |
| Zor negatifler `ek-zor/kaynak.json` (repoda yok) | `5fc0e81eea2346b42361732007c0ba667f3c26fab445856fcc2298f3d1b549e7` |
| FSD50K eğitim negatifleri `ek-fsd/kaynak.json` (repoda yok) | `51d605298eb111de28d15486d371e1fb19e58c1d49e6450a8ab1dd157104b1b9` |
| TIDL kalibrasyon girdisi `kalibrasyon_v6.npy` | `1fe7961e9d42cf5e4902d6d3dbb6036acbf07b4a2ae47e7be39f89562e407b7f` |
| Oturum listesi [`oturumlar_v6.csv`](oturumlar_v6.csv) | `e876bd0fed79c2c48b83b16a1f5446978686c5b0e3da0cdaad96a500ccb8173b` |
| Başlangıç ağırlığı `mn10_as_mAP_471.pt` (EfficientAT, MIT) | `0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e` |

## 20 Aralık gece · v8 denemesi: trafik gürültüsüne dayanıklılık (teslim değişmedi)

**Neden?** YouTube karışım deneyinde ([README](../README.md#sonuçlar)) trafik gürültüsü drone sesini kalabalıktan çok daha fazla maskeledi. Eğitimde drone örneklerine bindirilen gürültü havuzu negatif havuzuyla aynıydı. Trafik bu havuzun küçük bir parçasıydı ve drone için en düşük SNR −5 dB'di.

**Yeni veri.** [SONYC-UST v2.3](https://doi.org/10.5281/zenodo.3966543) (Cartwright vd., New York sokak sensörleri, CC BY 4.0). Disk sınırı nedeniyle 19 ses parçasından `audio-0` ve `audio-2` indirildi. İnsan sesi etiketi olan kayıtlar alınmadı. Konuşma taramasında 0,3'ü geçen kayıtlar da atıldı. `split=train` 35 sensörden 879 kayıt (2,4 saat) ve yalnız eğitimde kullanıldı (`ek-sonyc/kaynak.json` SHA-256 `e2c01778224101f57d1d749f8abf86275be231146493b41ec98ef713850a99e0`). `split=validate` ayrı 9 sensörden 243 kayıt ve yalnız aşağıdaki gürültülü kalibrasyon testinde kullanıldı.

**Yöntem.** `egit.py`'ye iki seçenek eklendi; verilmediklerinde eğitim değişmez:
- `--karistir DIZIN:PAY`: Paketi yalnız karıştırma gürültüsü havuzuna ekler.
- `--snr_alt`: Drone örneklerinde SNR alt sınırını değiştirir.

İki aday v6 tarifinin üstüne kuruldu:
- **v8a:** `--karistir ek-sonyc:0.35 --karistir ek-mavd:0.15 --snr_alt -10`
- **v8b:** v8a'ya ek olarak `--ek_negatif ek-sonyc:0.10 --ek_negatif ek-mavd:0.05` (aynı sokak sesleri drone-yok örneği olarak da)

**Gürültülü kalibrasyon testi ([`gurultu_karisim.py`](gurultu_karisim.py)).** Her `kal-v6` klibi kalibrasyon bölümündeki gürültüyle karıştırıldı. Havuzlar:
- **MAVD:** Montevideo, Rivera kalibrasyon kayıtları.
- **SONYC:** validate bölümü.

Test paketi kullanılmadı. Karar kuralı ve kabul koşulları sonuçlardan önce yazıldı:
1. Temiz `kal-v6`'da en az 494 drone, en az 50/73 Freesound ve en çok 4 yanlış alarm.
2. 0 ve −5 dB drone yakalamasında v6'dan en az 5 puan iyileşme.
3. Gürültüde yanlış alarmın en çok 1 puan artması.
4. Kartta doğrulama.

| Model, ayar | Temiz TP / 568 | Freesound / 73 | MAVD +5 / 0 / −5 dB | SONYC +5 / 0 / −5 dB | Saf gürültüde alarm (MAVD, SONYC; / 100) |
|---|---:|---:|---:|---:|---:|
| **v6 son, 2 s / 0,90 (teslim)** | **499** | **51** | %67 / %59 / %51 | %72 / %64 / %57 | 0, 3 |
| v3a, 2 s / 0,85 | 492 | 28 | %66 / %60 / %51 | %72 / %64 / %55 | 1, 2 |
| v4 en iyi, 2 s / 0,80 | 501 | 28 | %69 / %62 / %52 | %78 / %69 / %62 | 0, 10 |
| v7, 2 s / 0,90 | 496 | 46 | %67 / %59 / %51 | %69 / %63 / %55 | 0, 0 |
| v8a son, 2 s / 0,90 | 480 | 42 | %66 / %60 / %54 | %69 / %62 / %59 | 1, 5 |
| v8a en iyi, 1,5 s / 0,90 | 435 | 39 | %58 / %54 / %47 | %65 / %61 / %55 | 0, 10 |
| v8b en iyi, 2 s / 0,80 | 494 | 40 | %68 / %62 / %52 | %71 / %65 / %55 | 0, 0 |
| v8b son, 2 s / 0,90 | 487 | 41 | %66 / %61 / %52 | %68 / %60 / %52 | 0, 0 |

**Sonuç.** Hiçbir v8 adayı koşul 1'i ve 2'yi geçemedi. Daha düşük SNR ile yoğun trafik karışımı temiz seste yakalamayı ve görülmemiş drone başarısını düşürdü. Gürültüde ise ortalama 2 puandan fazla kazanç sağlamadı. **Teslim v6 olarak kaldı.** Ders: bu veri ve modelle gürültüdeki kayıp eğitim artırmasıyla kapanmıyor. Drone gürültüden 5 dB yüksekken bile 568 klibin üçte biri kaçıyor; bu kliplerin önemli bir kısmı zaten uzak ve zayıf drone kaydı. v8b'de sokak sesleri negatif olarak da verilince saf SONYC gürültüsündeki alarm 3/100'den 0/100'e indi. Bu, ileride şehir ortamı için izlenecek tek olumlu işaret.

## 19 Aralık · v6: Freesound'dan görülmemiş dronelar (teslim modeli)

**Neden?** Canlı denemede bir YouTube drone karşılaştırma videosu ve yeni kalibrasyon taraması v3a'nın eğitimde hiç duymadığı drone tiplerinde zayıf olduğunu gösterdi. Freesound'dan elle seçilen 73 kalibrasyon klibinde (Phantom 4 benzeri, Mavic Air 2 ve ev yapımı bir quad) v3a 2 s / 0,85 ayarında yalnız 28 klipte alarm verdi.

**Veri.** [`freesound_id_indir.py`](freesound_id_indir.py) elle seçilmiş Freesound kimliklerini indirir ve her klibin lisansını kendi sayfasından okur; yalnız CC0 ve CC BY kabul edilir. Bir RC helikopter kaydı listeden çıkarıldı. [`freesound_v6_yerlestir.py`](freesound_v6_yerlestir.py) yazarları SHA-256 sırasına göre dizer ve drone süresinin en az %30'u dolana kadar yazar bazında kalibrasyona, kalanı eğitime atar. Aynı yazarın kaydı iki bölüme girmez. 180 saniyeden uzun kayıtların ortası alınır. Konuşma taraması her zamanki kurallarla yapıldı: üç kalibrasyon kaydı konuşma yüzünden çıkarıldı, eğitimdeki 32 konuşmalı parça komşularıyla birlikte atıldı. Yedi zor negatif (üç helikopter, üç uçak, bir scooter) yalnız eğitimde ek negatif olarak kullanıldı. Klip başına yazar, lisans ve kullanım: [`freesound_v6.csv`](freesound_v6.csv). Lisanslar CC0 1.0 (54), CC BY 4.0 (8), CC BY 3.0 (6).

**Kalibrasyon seti `kal-v6`.** v4/v5'teki 962 klip ile Freesound'un 73 klibi: 1.035 klip (568 drone, 467 drone yok).

**Koşu.** v3a ile aynı ayarlar, `--izinli gece6-paket` ve ek negatif olarak `ek-zor:0.03` (13,4 dk):

```bash
export OTURUM_DOSYASI="$PWD/training/oturumlar_v6.csv"
python training/egit.py --model mn10 --ad v6_mn10 --adim 6000 --batch 128 --lr 0.0005 --isinma 300 \
  --dogrula_her 500 --tohum 42 --mikrofon --kayit_orani 0.15 --kayit_drone_orani 0.2 \
  --izinli "$VERI_DIZINI/gece6-paket" --ek_negatif "$VERI_DIZINI/ek-fsd:0.4" --ek_negatif "$ARSIV/ek-musan:0.2" \
  --ek_negatif "$ARSIV/ek-ruzgar:0.05" --ek_negatif "$VERI_DIZINI/ek-zor:0.03"
```

v7 aynı koşunun `ek-zor:0.10` ve `ek-mavd:0.10` ile tekrarıdır.

**Ön kayıt.** Sonuçlardan önce yazılan koşullar: (a) 2 s / 0,85 ayarında yanlış alarm v3a'dan en çok bir fazla (≤ 3), (b) Flip yakalaması en az 190/223, (c) Freesound yakalaması 28/73'ten fazla. v7 "son deneme" olarak işaretlendi; o da geçemezse v3a kalacaktı.

**Benchmark (CPU, `kal-v6`, 1.035 klip, hepsi 2 s / 0,85).** Bütün ağırlıklar aynı sette ölçüldü:

| Model | TP / 568 | Kaynak ort. | Flip / 223 | Freesound / 73 | DDL / 10 | FP / 467 | Klip F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 son | 509 | 0,872 | 209 | 29 | 9 | 8 | 0,938 |
| v3a en iyi (önceki teslim) | 492 | 0,858 | 193 | 28 | 9 | 2 | 0,927 |
| v4 en iyi | 491 | 0,856 | 193 | 27 | 9 | 0 | 0,927 |
| v5 son | 490 | 0,874 | 189 | 29 | 10 | 3 | 0,924 |
| v6 en iyi | 505 | 0,863 | 181 | 56 | 6 | 8 | 0,934 |
| **v6 son** | **519** | **0,904** | 194 | **55** | 8 | 8 | **0,948** |
| v7 | 516 | 0,915 | 192 | 53 | 9 | 6 | 0,947 |

Glasgow, İTÜ ve Kielce'nin 262 drone klibini bütün modeller yakaladı. v1–v7'nin 18 ağırlığının tam tablosu `raporlar/model_benchmark_19Aralik.pdf` (repoda yok).

**Ön kayda göre sonuç.** v6 ve v7 koşul (a)'yı geçemedi (2 s / 0,85'te 8 ve 6 yanlış alarm). v7'nin kuralla seçilen ayarı 2 s / 0,90 koşul (b)'yi geçemedi (Flip 180). Ön kayda göre teslim v3a kalacaktı.

**Ön kayıttan sapma.** Sonuçlar görüldükten sonra ekip önceliği açıkça belirledi: drone kaçırmamak, özellikle görülmemiş drone tiplerinde, ve kısa tepki süresi. Yeni ölçüt: ortalama en çok 2 s, yanlış alarm toplamda ve kaynak ortalamasında en çok %1; bu ayarlar içinde en çok drone yakalayan.

| Model ve ayar (CPU, `kal-v6`) | TP / 568 | Freesound / 73 | Flip / 223 | DDL / 10 | FP / 467 |
|---|---:|---:|---:|---:|---:|
| v3a, 2 s / 0,85 | 492 | 28 | 193 | 9 | 2 |
| v4 en iyi, 2 s / 0,80 | 501 | 28 | 202 | 9 | 3 |
| **v6 son, 2 s / 0,90** | 499 | **51** | 180 | 6 | 2 |
| v7, 2 s / 0,90 | 496 | 46 | 180 | 8 | 3 |

v4 toplamda iki klip fazla yakalıyor ama farkın tamamı tek drone modelinin kaydedildiği Flip'ten geliyor; görülmemiş dronelarda v3a ile aynı. v6 son görülmemiş drone yakalamasını iki katına çıkarıyor, bedeli Flip'te 13 ve DDL'de 3 klip. v6 son seçildi. Bu seçim kalibrasyon sonuçlarına bakılarak, sonradan konan bir ölçütle yapıldı ve öyle okunmalı.

**O1'de TIDL ile doğrulama (`kal-v6`).** 16 bit derlemede 161/161 düğüm C7x/MMA'da, 64 kalibrasyon girdisinde karar uyumu 64/64, en büyük olasılık farkı 0,087. Kartın TIDL çıktısıyla:

| Model ve ayar (O1, TIDL) | TP / 568 | Freesound / 73 | Flip / 223 | DDL / 10 | FP / 467 | İlk alarm ortancası |
|---|---:|---:|---:|---:|---:|---:|
| v3a, 2 s / 0,85 | 490 | 27 | 192 | 9 | 2 | 2 s |
| **v6 son, 2 s / 0,90** | **499** | **53** | 178 | 6 | 4 | 2 s |

v6'nın 4 yanlış alarmı %0,86; toplamda ve kaynak ortalamasında %1 sınırının içinde. Ayar karta göre değiştirilmedi.

**Test paketi (410 klip, O1, TIDL; bir kez ölçüldü).** Model ve eşik test paketi açılmadan sabitlendi.

| Ölçüm | v3a 2 s / 0,85 | v6 son 2 s / 0,90 |
|---|---:|---:|
| Klip F1 | 0,940 | 0,934 |
| TP / FN / FP / TN | 164 / 12 / 9 / 225 | 164 / 12 / 11 / 223 |
| Svanström drone (eğitimde hiç yok) | 19 / 28 | **23 / 28** |
| DDL Surrey drone | 18 / 19 | 15 / 19 |
| DJI Flip drone | 30 / 32 | 29 / 32 |
| Kielce, DroneNoise, ITU drone | 97 / 97 | 97 / 97 |
| Flip arka plan yanlış alarm | 6 / 29 | 7 / 29 |
| Svanström yanlış alarm | 0 / 46 | 1 / 46 (helikopter) |
| FSD50K yanlış alarm | 3 / 153 | 3 / 153 |

Testte toplam yakalama aynı kaldı. Görülmemiş kaynak Svanström'de 4 klip arttı, uzak DDL kliplerinde 3 azaldı; iki yanlış alarm fazla. F1 0,006 düştü. Bu sonuçla model değiştirilmedi.

## 18 Aralık · v5 denemesi: frekans kaydırma artırması (teslim değişmedi)

**Neden?** Eğitimdeki artırmalar (gürültü karıştırma, yankı, mikrofon tınısı, rüzgâr, SpecAugment) sesin perdesini değiştirmiyordu. Farklı drone'lar farklı pervane devrinde döndüğü için modelin görmediği drone'lara genellemesi bununla artabilir diye düşünüldü. Doppler kayması da aynı türden bir etki.

**Değişiklik.** `egit.py --frekans_kaydir ORAN`: Örneklerin yarısında STFT güç spektrumunun frekans ekseni `[1/(1+ORAN), 1+ORAN]` aralığından log-düzgün seçilen bir oranla ölçeklenir. Süre değişmez, toplam enerji korunur, iki sınıfa eşit uygulanır. Varsayılan 0 (kapalı), önceki eğitimler aynı kalır. Kart tarafı değişmez.

**Deney.** v3a ile aynı veri ve ayarlar (`gece3-paket`, `0d5114e`'deki `oturumlar.csv`, aynı ek negatifler, tohum 42), tek fark `--frekans_kaydir 0.15` (`--ad v5_mn10`, 25,6 dk). Karar kuralı sonuçlardan önce yazıldı: v4 ile aynı kural, kal-gece4 (962 klip), önce CPU.

| Aday | Seçilen ayar | TP | FN | FP | TN | Kaynak ort. yakalama | FAR |
|---|---|---:|---:|---:|---:|---:|---:|
| v3a (teslimdeki) | 4 s / 0,70 | 475 | 20 | 4 | 463 | 0,982 | 0,009 |
| v3a, teslimdeki ayar | 2 s / 0,85 | 464 | 31 | 2 | 465 | 0,953 | 0,004 |
| v5 en iyi | 2 s / 0,85 | 458 | 37 | 3 | 464 | 0,967 | 0,006 |
| v5 son | 2 s / 0,85 | 461 | 34 | 3 | 464 | 0,970 | 0,006 |

Kural kâğıt üstünde v5 son'u seçiyor: en iyiye farkı 0,013, tolerans içinde ve ortalama süresi daha kısa. Ancak kaynak bazında aynı 2 s / 0,85 ayarında bakıldığında:

| Kaynak | v3a | v5 son |
|---|---:|---:|
| DDL drone | 9/10 | 10/10 |
| Flip drone | 193/223 | 189/223 |
| Glasgow, İTÜ, Kielce drone | 262/262 | 262/262 |
| Yanlış alarm (FSD50K + MAVD) | 2 | 3 |

v5'in kaynak ortalamasındaki üstünlüğü tamamen 10 kliplik DDL'deki tek bir klipten geliyor. En büyük ve en zor kaynak Flip'te v5 geride (4 s / 0,70'te de 203'e karşı 198), toplam yakalama ve yanlış alarmda da geride. Kuralın ikinci adımı olan kartta TIDL taraması kart bağlı olmadığı için yapılamadı. Teslim v3a olarak bırakıldı; bu, kuralın kâğıt üstündeki sonucundan bilerek ayrılmaktır ve gerekçesi yukarıdaki tablodur. Eğitim içi doğrulama skoru da v5'te düşük (en iyi 0,843; v3a 0,857). Test seti bu karar için değerlendirilmedi.

## 17 Aralık akşam · v4 denemesi: Glasgow ve MAVD (teslim değişmedi)

Glasgow ve MAVD eklenince önceden yazılan seçim kuralına göre iyileşme görülmedi. **Teslim modeli v3a olarak kaldı.** Güncel `oturumlar.csv` Glasgow ve MAVD satırlarını da içeriyor. v3a için takım klasöründe paket hazırlığından önce `export OTURUM_DOSYASI="$PWD/training/oturumlar_v3a.csv"` çalıştırın. Güncel deneyler için `unset OTURUM_DOSYASI` ile varsayılana dönün.

**Yeni veri (ikisi de CC BY 4.0).**
- Glasgow *Drone Authentication via Acoustic Fingerprint* (Diao, Zhang 2022; doi:10.5525/gla.researchdata.1348; `glasgow_indir.py`). Makaledeki 24 drone (gövde + pervane birleşimi), iç mekân, 1 m ve 5 m'deki iki mikrofonla eşzamanlı kayıt. Bölme gövdeye göre: 01–05 eğitim (60 kayıt), 06 kalibrasyon (12), 07–08 test (12). Aynı uçuşun 1 m ve 5 m kaydı hep aynı bölümde. Drone kayıtlarında konuşma puanı en çok 0,03. Oda gürültüsü kaydı eğitim negatifi; konuşmalı parçaları komşularıyla atıldı.
- MAVD-traffic (Zinemanas, Cancela, Rocamora 2019; doi:10.5281/zenodo.3338727; `mavd_indir.py`). Veri setinin kendi train/validate bölmesi aynı sürekli kaydın parçalarını iki tarafa ayırdığı için kullanılmadı. Bölme kayıt gününe göre: Rivera 23 Eylül ve 15 Ekim eğitim negatifi (27 dosya, 1,74 saat, `ek_negatif.py --konusma-parca 0.3`), Rivera 22 Eylül ve 16 Ekim kalibrasyon. Kalibrasyonda bir kayıt konuşma nedeniyle dışarıda kaldı, biri Zenodo erişim sınırı yüzünden indirilemedi (`haric`). Test konumlarının (Acevedo, Magallanes, Templete) 16 kaydından 14'ü indirildi ve `oturumlar.csv`'de `test` olarak atandı; test paketine henüz eklenmedi, konuşma taraması yapılmadı.
- buzzOmeter böcek sesleri (CC0) Dryad otomatik indirmeye izin vermediği için alınamadı.

**Koşu.** `v4_mn10`: v3a ile aynı ayarlar, kayıt havuzuna Glasgow ve MAVD kalibrasyonu, ek negatiflere `ek-mavd:0.1` eklendi. Kalibrasyon 962 klibe çıktı (495 drone, 467 drone yok).

**Karşılaştırma (CPU, 962 kalibrasyon klibi).** Kural sonuçlar görülmeden yazıldı: her aday kendi `kart_esik.tara` ayarıyla; kaynak ortalaması yakalamada en iyiye 0,02 yakın olanlar arasında kısa ortalama süresi.

| Aday | Kuralın seçtiği ayar | TP | FN | FP | TN | Kaynak ort. yakalama | Kaynak ort. FAR |
|---|---|---:|---:|---:|---:|---:|---:|
| **v3a en iyi (teslim)** | 4 s / 0,70 | 475 | 20 | 4 | 463 | **0,982** | 0,003 |
| v4 en iyi | 2 s / 0,80 | 473 | 22 | 3 | 464 | 0,961 | 0,002 |
| v4 son | 2 s / 0,85 | 465 | 30 | 1 | 466 | 0,954 | 0,001 |

v4 farkı 0,021, tolerans 0,02: v3a kalır. Teslimdeki 2 s / 0,85 ayarında ikisi aynı yakalamayı veriyor (0,953); v4'ün yanlış alarmı 2'ye karşı 0. Bu fark 467 negatifte anlamlı sayılmaz. Test seti bu karar için hiç değerlendirilmedi.

**Daha büyük model (mn20, 2 kat geniş, AudioSet mAP 0,478).** Aynı v3 verisiyle 6000 adım eğitildi ve 765 kliplik v3 kalibrasyonunda tarandı. En iyi ağırlık 0,895, son ağırlık 2 s / 0,85'te 0,9425 kaynak ortalaması yakalama verdi. v3a son ağırlığı aynı ayarda 0,9414 veriyor. Kazanç yok, kartta hesap yaklaşık 4 kat. mn10'da kalındı.

## 17 Aralık öğle · v3: farklı saha ve mikrofon için daha çok drone verisi

**Önceki teslim modeli v3a**, en iyi ağırlık (4.500. adım), 2 s / 0,85: `drone_mn10.onnx` `18c5f3a5c5b58cbdeb31bf9127078a402faaae2f1aeb90ea8388e704c83ba682`, TIDL ağ `5f215c64093b657862e2ffc6dcc8552caab3073826626d411a8d69bf4a24f41b`, `v3a_mn10/en_iyi.pt` `877b8033d3efb743a7832436597f35f6a05c2156a845710fe030b38ed35dd2eb`, `gece3-paket/kaynak.json` `64456ac0c4f78f03cf4f0eaee24c788b2f95032139bd3d2c774983308837a44f`, TIDL kalibrasyon girdisi `90efad1e49930b56da253e6b55f4a9a9f09d11b21059c51a4684e999f01c7437`.

**Neden?** v2'nin zayıf kalan iki yanı vardı: farklı mikrofon ve sahada (testte Svanström) yakalama ve Flip arka plan kayıtlarındaki yanlış alarmlar. Bu klipler test setinde olduğu için onlara bakarak ayar yapılmadı. Bunun yerine genel çözüm denendi: daha çok saha, mikrofon ve drone tipi.

**Yeni veri.** [DroneNoise Database](https://doi.org/10.17866/rd.salford.22133411.v3) (Ramos-Romero, Green, Asensio, Torija; Salford; CC BY 4.0), `dronenoise_indir.py`:
- Kayıtlar: Edzell (İskoçya), 17 Ağustos 2022.
- Dronelar: DJI Mini 3 Pro, FPV, Mavic 3 ve Yuneec; 10 m yükseklikte 15 m/s geçiş ve askıda uçuş.
- Mikrofon: Yerdeki dizinin M1, M5 ve M9 mikrofonları.
- Kırpma: Geçişlerde drone yalnız yakındayken duyulduğu için tepe seviyesinin 10 dB altına kadar olan bölüm alındı.
- Ayrım: DJI Mini 3 Pro yalnız testte. Diğer üç drone'un 3. uçuşları kalibrasyonda, kalanı eğitimde.

**Parça düzeyinde konuşma ayıklama.** v2'de konuşma işareti alan eğitim kaydı tamamen dışarıda kalıyordu. v3'te 10 saniyelik parçası 0,30'u geçen kısım ve iki komşu parça atılıyor; kalanı kullanılıyor (`izinli.py`, `haric_parcalar` sütunu). Kalibrasyon kayıtlarında kural v2 ile aynı. Böylece Kielce'den 58, Flip'ten 53 ve ITU'dan 5 kaydın konuşmasız bölümü eğitime döndü.

| Bölüm | Drone penceresi | Drone yok penceresi |
|---|---:|---:|
| Eğitim (kayıt havuzu) | 30.113 (251 dk; v2'de 197 dk) | 5.417 (45 dk) |
| Kalibrasyon | 7.559 | 10.605 |

Aynı ek negatif paketleri ve aynı ayarlar kullanıldı (`--ad v3a_mn10`). Ek bir aday (`v3b_mn10`) `--ortam` ile yankı, hoparlör ve uzaklık benzetimi de denedi; kalibrasyonda geride kaldı.

**Seçim (O1, TIDL, aynı 765 kalibrasyon klibi, aynı kural).** v2 ve v3a birlikte değerlendirildi. En yüksek kaynak ortalaması yakalama v3a'nın 4 s / 0,70 ayarında (%95,5). Kural en iyiye 2 puan yakın ayarlar içinden en kısa ortalamayı seçti.

| Aday ve ayar | TP | FP | Klip F1 | Kaynak ort. yakalama | İlk alarm |
|---|---:|---:|---:|---:|---:|
| v2 son ağırlık, 1 s / 0,95 | 318 | 1 | 0,949 | 0,915 | 1 s |
| **v3a, 2 s / 0,85 (seçilen)** | **319** | **2** | **0,949** | **0,940** | **2 s** |
| v3a, 3 s / 0,80 | 322 | 4 | 0,951 | 0,944 | 3 s |
| v3a, 4 s / 0,70 | 332 | 4 | 0,967 | 0,955 | 4 s |

v3a'nın CPU'daki taramasında 4 s / 0,70 ayarı %97,8 yakalamaya çıkıyordu. TIDL 16 bit derlemede karar uyumu 63/64 (en büyük olasılık farkı 0,076) olduğu için seçim kartın kendi çıktısıyla yapıldı.

## 17 Aralık sabah · v2: gündelik zor negatifler ve Kielce (`9a34636`)

**Neden?** İlk teslim adayı (`96f12a3`) kalibrasyonda yalnız 51 negatif klip görmüştü. Gündelik seslerle genişletilen kalibrasyonda F1'i 0,851'e düştü; yanlış alarmı sınırda tutmak için 0,97 eşik gerekiyordu.

**Yeni veri.**

| Kaynak | Araç | Kullanım | Ayrıntı |
|---|---|---|---|
| [FSD50K](https://doi.org/10.5281/zenodo.4060432) (Fonseca vd. 2022) | `fsd50k_indir.py`, `fsd50k_kaydet.py` | eğitim negatifi, kalibrasyon, test | Yalnız CC0 1.0 ve CC BY 3.0 klipler. İnsan sesi etiketli ve başlığında drone geçen klipler alınmadı. Gruplar: motor ve makine, taşıt, doğa ve hava, insan hareketi (yürüme, alkış, kalabalık uğultusu), ev ve gündelik, uyarı ve müzik. Arşiv parçalarının tamamı indirilmedi; klipler merkez dizinden HTTP Range ile alındı ve CRC ile doğrulandı. |
| [Kielce UAV](https://doi.org/10.5281/zenodo.15190811) (Mięsikowska 2023) | `kielce_indir.py` | eğitim, kalibrasyon, test | OLYMPUSLS11 kayıtları; `sekwencja` komut dizileri alınmadı. Konum başına bir kayıt, 153 kayıt. |

**Ayrımlar.** FSD50K'de dev ve eval bölümlerinin kayıtçıları ortak değil. Dev kayıtçılarının %12'si kalibrasyona, kalanı eğitime ayrıldı; eval yalnız testte. Kielce'de saha düzeyinde ayrım `oturumlar.csv`'deki gibi: D1–D11 eğitim, D12–D13 kalibrasyon, Łapalice D14–D17 test. D14–D16 eğitimde olmayan altı pervaneli modeller.

**Konuşma.** Bütün yeni kayıtlar aynı AudioSet taramasından geçti. Kielce'de Whisper, operatörlerin konum söylediği Lehçe konuşmayı doğruladı; bu yüzden Kielce için eşik 0,30 alındı ve 153 kaydın 82'si kaldı. FSD50K'de eğitimden 198, kalibrasyon ve testten 42 klip çıkarıldı. Kalabalık uğultusu ancak konuşma puanı 0,50'nin altındaysa alındı.

| Bölüm | Drone penceresi | Drone yok penceresi |
|---|---:|---:|
| Eğitim (kayıt havuzu) | 23.633 (197 dk; ITU, Flip, Surrey, Kielce) | 3.918 (33 dk) |
| Eğitim (ek negatif) | — | FSD50K 38.480 (5,3 sa), MUSAN 25.389 (3,5 sa), RWTH 921 |
| Kalibrasyon | 7.466 (62 dk) | 10.605 (88 dk; 264 FSD50K klibi dahil) |

```bash
python training/fsd50k_indir.py --meta FSD50K.metadata.zip --gt FSD50K.ground_truth.zip --hedef "$VERI_DIZINI/fsd" \
    --egitim 2400 --kalibrasyon 300 --test 160
python training/kielce_indir.py --konum-basi 1
python training/ek_negatif.py --kaynak fsd50k_cc0_ccby --kanit "..." --dizin "$VERI_DIZINI/fsd/egitim" --hedef "$VERI_DIZINI/ek-fsd" --konusma <tarama>
python training/fsd50k_kaydet.py --fsd "$VERI_DIZINI/fsd" --konusma <tarama>
python training/izinli.py --hazirla "$VERI_DIZINI/gece2-liste.csv" --hedef "$VERI_DIZINI/gece2-paket"
python training/egit.py --izinli "$VERI_DIZINI/gece2-paket" --ek_negatif "$VERI_DIZINI/ek-fsd:0.4" \
    --ek_negatif <ek-musan>:0.2 --ek_negatif <ek-ruzgar>:0.05 --model mn10 --adim 6000 --batch 128 --mikrofon \
    --dogrula_her 500 --isinma 300 --ad v2_mn10
```

Örnekleme payları: pozitiflerde dört kaynak eşit (%25). Negatiflerde FSD50K %30,4, Flip %22,8, ITU %22,8, MUSAN %19, rüzgâr %5. Eğitim RTX 3050'de 12,9 dakika sürdü.

**Seçim.** `kart_esik.py` kuralı 17 Aralık 08.00'de, v2 görülmeden güncellendi:
- Yanlış alarm hem toplamda hem kaynak ortalamasında en fazla %1.
- Kaynak ortalaması yakalamada en iyiye 2 puan yakın ayarlar içinden en kısa ortalama süresi seçilir.

İki v2 ağırlığı da 16 bit derlendi ve O1'de TIDL ile 765 kalibrasyon klibinde (351 drone, 414 drone yok) tarandı:

| Aday ve ayar | TP | FN | FP | TN | Klip F1 | Kaynak ort. yakalama | İlk alarm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Önceki teslim (`gece_mn10_ek`), 1 s / 0,97 (CPU) | 262 | 89 | 3 | 411 | 0,851 | 0,802 | 1,5 s |
| v2 en iyi ağırlık, 4 s / 0,80 | 329 | 22 | 4 | 410 | 0,962 | 0,928 | 4,0 s |
| **v2 son ağırlık, 1 s / 0,95 (seçilen)** | **318** | **33** | **1** | **413** | **0,949** | **0,915** | **1,0 s** |

## 17 Aralık gece · İlk izinli eğitim (`96f12a3`, A bilgisayarı, RTX 3050)

Bu koşu DADS, ESC-50, Freesound ve Kielce kullanmaz. Eski öğretmen, eski ağırlık veya önbellek kullanılmadı. Başlangıç ağırlıkları yalnız EfficientAT'in AudioSet ön eğitimli dosyalarıdır (MIT). Dosya özetleri `agirlik_indir.sh` içindekilerle eşleşti.

**Kayıt havuzu (`izinli.py`).** `oturumlar.csv`'de `egitim` veya `kalibrasyon` atanmış ITU ARIS, DJI Flip ve DDL Surrey kayıtları aday alındı. Her kayıt AudioSet mn10 ile 10 saniyelik parçalar halinde konuşma için tarandı. Herhangi bir parçası 0,50'yi geçen 66 kayıt onaylanmadı. Bunların çoğu Flip 1 Temmuz ve 22 Mayıs uçuşlarıdır. Whisper ile yapılan ikinci kontrolde bu kayıtlarda anlaşılır konuşma çıktı. Onaylanan 217 kayıt şöyle dağıldı:

| Bölüm | Drone penceresi | Drone yok penceresi |
|---|---:|---:|
| Eğitim | 18.292 (152 dk) | 3.918 (33 dk) |
| Kalibrasyon | 5.582 (47 dk) | 1.077 (9 dk) |

**Yalnız eğitimde ek negatifler (`ek_negatif.py`).** Kayıt havuzunda drone olmayan ses az olduğu için iki ek gürültü paketi eğitime negatif ve karıştırma gürültüsü olarak eklendi. Bu paketler kalibrasyona girmez. Ağırlık ve eşik seçimi yalnız yukarıdaki kalibrasyon kayıtlarından yapılır.

| Paket | Kaynak | Lisans | Kullanılan |
|---|---|---|---|
| `musan_ccby` | [MUSAN](https://www.openslr.org/17) noise (free-sound, sound-bible), Snyder, Chen ve Povey (2015), arXiv:1510.08484 | CC BY 4.0. Derlem README'si: tüm dosyalar CC veya ABD kamu malı, ticari kullanımı yasaklayan içerik yok | 628 dosya, 3,5 saat. Konuşma puanı 0,50'yi geçen 31 dosya çıkarıldı. |
| `ruzgar_rwth_mit` | [RWTH Aachen IND Wind Noise Database](https://www.iks.rwth-aachen.de/forschung/tools-downloads/databases/wind-noise-database/) v1.0 | MIT (arşivdeki `license.txt`) | 10 dosya, 8 dakika |

```bash
python training/izinli.py --hazirla "$VERI_DIZINI/gece-liste.csv" --hedef "$VERI_DIZINI/gece-paket"
python training/ek_negatif.py --kaynak musan_ccby --kanit "..." --dizin <musan> --hedef <ek-musan> --konusma <tarama.json>
python training/ek_negatif.py --kaynak ruzgar_rwth_mit --kanit "..." --dizin <wind_noise_database> --hedef <ek-ruzgar>
python training/egit.py --izinli "$VERI_DIZINI/gece-paket" --ek_negatif <ek-musan>:0.3 --ek_negatif <ek-ruzgar>:0.08 \
    --model mn10 --adim 6000 --batch 128 --mikrofon --dogrula_her 500 --isinma 300 --ad gece_mn10_ek
```

`gece-liste.csv` her kayıt için kaynak, kullanım, SHA-256, lisans kanıtı ve konuşma puanını tutar. Ek paketlerin `kaynak.json` dosyaları her ses dosyasının özetini, lisans kanıtını ve atlanan dosyaları listeler. Ses dosyaları Git'e girmez.

**Aday seçimi.** Dört aday aynı kalibrasyon klipleriyle `kart_esik.py` kuralına göre karşılaştırıldı. Tablolar [ölçüm günlüğünde](../docs/olcum.md#17-aralık-gece--izinli-veriyle-yeni-modeller).

| Aday | Kalibrasyon A F1 (313 klip) | Kalibrasyon B F1 (375 klip) | Sonuç |
|---|---:|---:|---|
| `gece_mn10` (yalnız kayıt havuzu) | 0,906 | 0,839 | — |
| **`gece_mn10_ek` (+ MUSAN, rüzgâr)** | **0,950** | **0,948** | **teslim** |
| `gece_ogrenci_mn10` (mn40 öğretmenden damıtma, 2.000 adım öğretmen) | 0,922 | 0,937 | Kural sağlanmadı |
| Eski depo modeli `d8fb410` | 0,954 | 0,883 | İzin belgesi yok, aday dışı |

Seçilen ayarla ONNX aktarıldı, `derleme/kalibrasyon_hazirla.py --izinli` ile yalnız onaylı eğitim pencerelerinden 64 TIDL kalibrasyon girdisi üretildi ve 16 bit derlendi. Karar ayarı O1'in TIDL çıktısıyla yeniden tarandı ve 5 s / 0,80 doğrulandı.

## 17 Aralık · Eğitim bilgisayarında çalıştırma

Bash komutlarını `takimlar/knowledge` içinde çalıştırın. `VERI_DIZINI`, `kayitlar/` ve `agirliklar/` dizinlerinin bulunduğu gerçek arşiv köküdür. Aşağıdaki varsayılan yol depo yanındaki `data` dizinini kullanır. Her yeni denemede ayrı dizin adı seçin.

```bash
export VERI_DIZINI="${VERI_DIZINI:-$(cd ../../.. && pwd)/data}"
python training/kayitlar.py
python training/izinli_testi.py --egitim
python training/izinli.py --listele "$VERI_DIZINI/aday17.csv"
```

İlk deneme geçici sesler ve rastgele ağırlıklar kullanır. Gerçek eğitim için CSV'de kaynak, kullanım ve SHA-256 değerlerini koruyun. Kaydı ve kullanım iznini inceledikten sonra `kanit` sütununa lisans bağlantısı veya kayıt belgesi kimliğini, `onay` sütununa `evet` yazın. Onaysız satırlar alınmaz. Kaynak teyidi insan sorumluluğundadır.

Bu yol yalnız ITU, Kielce, Surrey, Flip, DroneNoise, FSD50K (yalnız kalibrasyon) ve ekibin kendi kayıtlarını aday gösterir (`izinli.py` `KAYNAKLAR`). Test, DADS ve ESC-50 bu yola girmez. MUSAN, RWTH rüzgâr ve FSD50K eğitim klipleri `ek_negatif.py` paketleriyle yalnız eğitimde kullanılır. Dosyalar 16 kHz mono PCM16 olmalı. Eğitim ve kalibrasyonda iki sınıf da gerekli. Eşik taraması iki sınıfta da en az bir 10 saniyelik kalibrasyon örneği ister.

```bash
P="$VERI_DIZINI/izinli17"
python training/izinli.py --hazirla "$VERI_DIZINI/aday17.csv" --hedef "$P"
python training/egit.py --izinli "$P" --model mn10 --adim 1 --batch 4 --ad prova17
```

`kaynak.json` ve `ses.pcm` özel çalışma alanında kalır. Onaylı listeyi ve başlangıç ağırlıklarının özetlerini saklayın. Aynı adla önceki koşu üzerine yazılmaz. Standart mn10 ve mn40 başlangıç dosyalarını ekip ayrıca doğrulamalı.

**İki eğitim seçeneğinden birini kullanın.** Öğretmen için yeterli zaman varsa aşağıdaki önceki adım sayılarını başlangıç ayarı olarak deneyin.

```bash
python training/egit.py --izinli "$P" --model mn40 --adim 6000 --batch 128 --mikrofon --ad ogretmen17 &&
python training/egit.py --izinli "$P" --model mn10 --adim 10000 --mikrofon --ad ogrenci17 --ogretmen "$VERI_DIZINI/egitim/ogretmen17/en_iyi.pt"
```

Doğrudan mn10 seçeneği için önceki iki komut yerine aşağıdaki komutu kullanın.

```bash
python training/egit.py --izinli "$P" --model mn10 --adim 10000 --mikrofon --ad ogrenci17
```

**Model seçimi ve derleme.** `esik/` çıktısında `secilen` boşsa durun. Ayarlar kendiliğinden güncellenmez. Kalibrasyon kararını raporlayın ve seçilen ayarları teslim kopyasında uygulayın. ONNX aktarımını ve derlemeyi ayrı kopyada yapın. TIDL klasöründeki eski `kalibrasyon.npy` dosyası varsa önce saklayın.

```bash
M="$VERI_DIZINI/egitim/ogrenci17/en_iyi.pt"
python training/esik_havuz.py "$M" --izinli "$P"
```

```bash
python training/onnx_aktar.py "$M" --cikti model/aday17.onnx &&
python derleme/kalibrasyon_hazirla.py --izinli "$P" --n 64 &&
CIKTI=model/artifacts17 bash derleme/derle.sh model/aday17.onnx 16
```

Aday dosyalar varsayılan modeli değiştirmez. Kartta yeni adayı ölçmek için ayrı teslim kopyasında ONNX ve eşleşen artifacts dizinini birlikte varsayılan yollara alın. Gerçek ölçümden önce dosya özetlerini tekrar karşılaştırın.

## Oturum atamaları ve ayrım kontrolleri

`oturumlar.csv` her kaydın kullanımını tutar: 240 eğitim, 325 kalibrasyon, 247 test ve 3 hariç oturum. Oturum sayısı kayıt ya da klip sayısı değildir. FSD50K klipleri birer oturumdur.

- **Birebir kopya:** `ayrim_kontrol.py` bölümler arasında aynı PCM bloğu bulunmadığını doğrular.
- **Hoparlörden yeniden kayıt:** Flip'in eğitimdeki yeniden oynatma kayıtları FSD50K'den alınmış özgün seslerdir. Flip'in kayıt üst verisindeki 45 Freesound kimliği indirilen FSD50K klipleriyle karşılaştırıldı. Üç test oturumunun (`fsd-94676`, `fsd-371510`, `fsd-395734`) özgün sesi Flip eğitim kayıtlarında hoparlörden çalınmıştı. Bu oturumlar `haric` yapıldı, iki test klibi paketten çıkarıldı.
- **İzinli paketler:** `gece3-paket` bu değişiklikten önceki oturum listesiyle (SHA-256 `c73550c1…`) hazırlandı; yalnız test oturumları değiştiği için paket içeriği aynıdır. Yeniden üretimde paketi güncel listeyle yeniden hazırlayın.
- **Konuşma taraması:** `konusma_tara.py` (AudioSet mn10, konuşma sınıfları 0–5, 10 s parçalar). Eşikler dosyanın başında. v3 için sonuçlar: Kielce eğitim kayıtlarından 61'i, Flip'ten 50'si işaretlendi; bunların konuşmasız kısımları kullanıldı. FSD50K'de eğitimden 198, kalibrasyon ve testten 42, MUSAN'dan 31 dosya çıkarıldı. İşaretli parçaların bir bölümü Whisper ile yazıya dökülerek kontrol edildi. Test paketinin kulakla dinlenmesi ayrıca yapılacak.

## Ortam ve veri

```bash
python --version
python -m pip check
python -m pip freeze
sha256sum model/drone_mn10.onnx model/artifacts/*.bin
```

`requirements-egitim.txt` eğitim bağımlılıklarını listeler. Çalışan makinedeki PyTorch, torchaudio, torchvision ve CUDA sürümlerini çıktıdan doğrulayın. Eski kurulum satırları temiz ortamda bu incelemede denenmedi. Ham veriler Git dışında kalır.

| Ad | İçerik | Boyut | Lisans | Kaynak |
|---|---|---|---|---|
| `dads` | 180k klip, drone / drone yok, 16 kHz | 6.8 GB | MIT (alt kaynaklar farklı lisanslı) | [HuggingFace](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples) |
| `esc50` | 2000 klip, 50 çevresel ses sınıfı | 0.6 GB | CC BY-NC 3.0 | [GitHub](https://github.com/karolpiczak/ESC-50) |
| `musan` | 774 gürültü kaydı (HF yansısı; orijinali 929) (yalnızca `noise/`) | 0.6 GB | CC BY 4.0 | [OpenSLR 17](https://www.openslr.org/17) |
| `ruzgar` | Gerçek mikrofon rüzgâr gürültüsü | 18 MB | MIT | [RWTH Aachen IKS](https://www.iks.rwth-aachen.de/forschung/tools-downloads/databases/wind-noise-database/) |
| `freesound` | Ev aletleri (zor negatif): fön, fan, süpürge, klima; 853 klip, ~19 saat. `python training/freesound_indir.py fon fan supurge klima` ile iner | 2.2 GB | klip başına CC0 / CC-BY / CC-BY-NC / Sampling+ (`data/freesound/<sinif>/liste.csv`) | [Freesound](https://freesound.org) (arama: [WavCaps](https://huggingface.co/datasets/cvssp/WavCaps) meta verisi) |

Ek açık kayıtlar için `acik_veri_indir.sh` ve `acik_veri_hazirla.py` bulunur. Surrey ve Flip üç bölümde de atanmış. Kendi kayıtlarımızın beşi eğitime, dördü kalibrasyona ayrılmış. Dosyaların gerçekten kullanıldığını günlükle doğrulayın. [Test üretimi ve kaynaklar](../test-seti/README.md).

## Önceki eğitim tarifi

Aşağıdaki komutlar önceki ekip belgesinden korunmuştur. Gerçek koşunun günlüğüyle karşılaştırılmalı. Teslim modelinin üzerine yazmamak için denemeleri ayrı bir çalışma kopyasında yapın. Veri yolları varsayılan dizilime göredir.

```bash
python training/hazirla.py --isci 2                     # 0,5 s'lik int16 parçalar -> data/hazir/
python training/sizinti_kontrol.py esc5 --kaydet        # ESC-50 fold 5 DADS'ta var mı? Varsa eğitimden çıkar
python training/egit.py --model mn40 --adim 6000 --batch 128 --kayit_drone_orani 0.5 --mikrofon --ad acik_ogretmen_mn40
python training/egit.py --model mn10 --adim 10000 --kayit_drone_orani 0.5 --mikrofon \
    --ogretmen ../../../data/egitim/acik_ogretmen_mn40/en_iyi.pt --ad acik_ogrenci_mn10
python training/esik_havuz.py ../../../data/egitim/acik_ogrenci_mn10/en_iyi.pt   # karar kuralı -> src/cikarim.py
python training/onnx_aktar.py ../../../data/egitim/acik_ogrenci_mn10/en_iyi.pt   # -> model/drone_mn10.onnx
python derleme/kalibrasyon_hazirla.py --n 64 && bash derleme/derle.sh model/drone_mn10.onnx 16   # -> model/artifacts/
```


## Aynı veriyle model karşılaştırması

```bash
python training/karsilastir.py --izinli "$P" --cikti "$VERI_DIZINI/kiyas17.json" model/drone_mn10.onnx model/aday17.onnx
```

CPU üzerinde her kayıt ayrı tutulur. Aynı 10 saniyelik kalibrasyon kesitleri ve sabit karar ayarları tüm adaylara uygulanır. Sonuç dosyasında model özeti, toplam ve kaynak bazında hata sayıları vardır. Bu karşılaştırma jüri testi yerine geçmez.

## Deney kararı

Aynı kalibrasyon listesinde kaynak başına örnek, TP, FP, FN, F1 ve yanlış alarm oranını yazın. En düşük performanslı kaynağın örnek sayısını da verin. Veri artırma, damıtma veya model boyutunun faydasını ancak aynı bölmede tek değişkenli karşılaştırma varsa iddia edin. Test sonuçlarını ayar seçimine geri beslemeyin. [Sinyal seviyesi deneyi ve saha protokolü](../docs/saha.md).
