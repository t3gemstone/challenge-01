# O1 ile gerçek parça ölçümleri

## Altı nesnelik saha turu

Operatörün bildirdiği ekran ve referans değerleri aşağıdadır. Tüm değerler mm cinsindendir. Fark, ekran değerinden referans çıkarılarak hesaplandı. Kenarlar uzun ve kısa olarak eşleştirildi. Peçetenin referansının ilk bildirim sırası [ham kayıtta](alti-nesne.json) korundu.

| Nesne | O1 ekranı | Referans | Fark |
| --- | ---: | ---: | ---: |
| Kart | 87,1 × 54,5 | 85,6 × 53,7 | +1,5 / +0,8 |
| Anahtarlık | Ø 36,7 | Ø 36,7 | 0,0 |
| A4 | 297,1 × 210,0 | 297,0 × 210,0 nominal | +0,1 / 0,0 |
| Peçete | 118,0 × 117,7 | 116,8 × 115,2 | +1,2 / +2,5 |
| Defter | 214,8 × 150,8 | Tel dahil ölçü bilinmiyor | — |
| Yeşil nesne | 81,6 × 71,3 | 79,4 × 69,7 | +2,2 / +1,6 |

Ölçüm düzlemine düz oturmayan nesneler kapsam dışında tutuldu. A4 kalibrasyon kontrolü için kullanıldı. A5 defterin tel dahil dış boyutları için bağımsız referans bulunmuyor. Bu nedenle A4 ve defter hata hesabına katılmadı.

Kart, anahtarlık, peçete ve yeşil nesne üzerindeki yedi boyutun ortalama mutlak hatası **1,40 mm** oldu. Her boyut eşit ağırlıkta değerlendirildi. Anahtarlığın çapı ve kartın kısa kenarı 1 mm toleransını karşıladı. Anahtarlıktaki eşitlik bildirilen 0,1 mm çözünürlük için geçerli.

Ölçülen altı kenarın tamamı referanstan büyük çıktı. En büyük sapma peçetenin kısa kenarında görüldü (+2,5 mm). Bu sonuçlar yalnızca bu saha turuna aittir ve sentetik jüri puanına katılmadı.

## Önceki iki parçalı A4 kalibrasyon denemesi

USB kamera ve HDMI ile aynı oturumda her parça için ilk yedi kararlı ölçümden çıkan değeri kaydettik. Referanslar operatör tarafından bildirildi. Ölçü aletinin hassasiyeti bilinmiyor.

| Boyut | Referans (mm) | Canlı O1 (mm) | Mutlak hata (mm) |
| --- | ---: | ---: | ---: |
| Siyah dairenin çapı | 36,71 | 36,70 | 0,01 |
| Dikdörtgenin uzun kenarı | 85,50 | 87,30 | 1,80 |
| Dikdörtgenin kısa kenarı | 53,98 | 54,66 | 0,68 |

Sonuçlar iki ondalığa yuvarlandı. Dikdörtgenin uzun kenarı 1 mm toleransını aştı. İki parça üzerinden sistemin genel doğruluğu belirlenemez.

## Aynı karede lens düzeltmesi deneyi

Kaydedilen işaretsiz girdileri O1 CPU’sunda [saha kontrol aracıyla](../../../training/saha_kontrol.py) tekrar işledik. A4’ün kenarlarından kestirilen katsayı 0,027 oldu. Tek kare sonuçları, zamana yayılan canlı sonuçtan farklı olabilir.

| Boyut | Düzeltmesiz (mm) | Deneysel düzeltme (mm) |
| --- | ---: | ---: |
| Siyah dairenin çapı | 36,72 | 36,21 |
| Dikdörtgenin uzun kenarı | 87,31 | 85,85 |
| Dikdörtgenin kısa kenarı | 54,66 | 54,03 |

Düzeltme iki kenarda hatayı azaltırken dairenin çapında artırdı. Bu nedenle canlı uygulamada etkinleştirilmedi. [Sayısal sonuçlar](tekrar.json) · [Yöntem](../../O1.md#a4-ile-lens-düzeltmesi)

## Önceki oturum

[İlk siyah parça kaydında](01.png) O1 değeri 37,58 mm idi. Operatörün aynı parça için düzelttiği 36,71 mm referansa göre hata 0,87 mm oldu. [Kalın gri disk](02.png) farklı ölçüm düzlemi nedeniyle ince parça karşılaştırmasının dışında tutuldu. [İlk kayıtlar](olcumler.json) işaretli HDMI görüntülerine dayanır.

Saha kayıtları eğitim veya jüri girdisi olarak kullanılmadı. Yeni çekimlerin kamera görüntüleri depoya eklenmedi.
