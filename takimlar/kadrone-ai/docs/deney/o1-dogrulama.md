# Fiziksel O1 doğrulaması

Son jüri koşusu için kullanılan kaynak sürümü `a2cdd55`. Test öncesinde karttaki jüri betikleri, kaynaklar, modeller ve test dosyaları depodaki SHA-256 özetleriyle karşılaştırıldı. eMMC üzerinde Gemstone OS Minimal v2026.3, Ubuntu 22.04.5 LTS, Python 3.10.12, Edge AI SDK 11.0 ve ONNX Runtime 1.15.0 kullanıldı. Şartnamedeki Minimal v2026.1 üzerinde tekrar yapılmadı.

## Ağ yalıtımlı jüri koşusu

HDMI servisi kapalıyken [jüri komutları](../../README.md#kurulum-ve-çalıştırma) çalıştırıldı. Aşağıdaki satırlar sırasıyla `ozet.json` ve `kadrone-ai/calistirma.log` dosyalarından seçildi.

```text
"internetsiz": true,
"takim": "kadrone-ai",
"durum": "basarili",
"hata": null,
$ unshare --net sh -c 'ip link set lo up && exec "$@"' sh bash degerlendir.sh
Final number of subgraphs created are : 1, - Offloaded Nodes - 23, Total Nodes - 23
```

[Ham sonuc.json](o1-son-kontrol.json) · [C7x derleme ve çalışma zamanı kaydı](o1-c7x.txt)

## Otomatik açılış ve kaynak kullanımı

Kart açıldıktan sonra `gemmetric-hdmi` otomatik başladı. Linux açılışından itibaren saniye cinsinden ölçülen günlük zamanları aşağıdadır. Bunlar güç verildiği andan itibaren geçen süreyi ölçmez. Bu oturumda Ethernet bakım bağlantısı vardı.

| Olay | Saniye |
| --- | ---: |
| systemd servisi etkin | 11,30 |
| HDMI 1024 × 768 | 18,82 |
| TIDL 23/23 düğüm aktarımı | 19,70 |
| USB kamera 640 × 480 | 20,69 |
| Klavye hazır | 20,70 |

[Kaynak ölçüm aracı](../../hdmi/kaynak.py) A4 kalibrasyonu beklenirken çalıştırıldı. USB kamera ve önizleme açıktı. [61 örneklik ölçümün özeti](o1-kaynak.json) 60,01 saniyeyi kapsıyor. Bu süre içinde servis yeniden başlamadı.

| Ölçüm | A4 bekleme |
| --- | ---: |
| Ortalama süreç CPU kullanımı | %138,95 |
| Örneklenen en yüksek süreç RSS değeri | 182,42 MiB |
| Okunan en yüksek sistem sıcaklığı | 52,37 °C |

CPU yüzdesinde bir çekirdeğin tam kullanımı %100 kabul edildi. Bekleme ölçümü modelin sürekli çıkarım yükünü göstermez. [Ölçümü tekrarlama](../O1.md#canlı-uygulamanın-kaynak-kullanımı)

## Canlı çalışma

Jüri koşusundan sonra HDMI servisi yeniden başlatıldı. Servis günlüğünden seçilen satırlar aşağıdadır.

```text
HDMI 1024 768
Final number of subgraphs created are : 1, - Offloaded Nodes - 23, Total Nodes - 23
USB kamera /dev/video2 (480, 640, 3)
Yön tuşları hazır
```

USB UVC kamera (640 × 480, YUYV), USB klavye ve HDMI monitörle ölçü değerinin ekranda göründüğü operatör tarafından doğrulandı. Ethernet bakım bağlantısı bu denemede takılıydı. Ağ yalıtımı yukarıdaki jüri koşusuna aittir. Canlı denemede kumpasla hata ölçülmedi. Kamera ve önizleme hızları jüri testinin işleme hızından farklıdır.

### USB kamera ve HDMI hız kayıtları

Önceki saha oturumunun günlüğünden art arda 30 kayıt alındı. [Ham hız değerleri](o1-canli-fps.csv) günlük sırasındadır. Kamera 640 × 480, HDMI çıkışı 1024 × 768 çözünürlükteydi.

| Akış | En düşük FPS | Medyan FPS | En yüksek FPS |
| --- | ---: | ---: | ---: |
| USB kamera | 15,8 | 15,8 | 30,0 |
| HDMI önizleme | 13,8 | 15,8 | 30,1 |

Kamera hızı son 30 kareye, önizleme hızı yaklaşık üç saniyede ekran belleğine yazılan karelere dayanır. Pencereler farklı olduğu için anlık değerler küçük farklar gösterebilir. Uygulama bu değerleri yaklaşık 30 saniyede bir günlüğe yazar. Kayıtlar sabit 30 FPS garantisi vermez. Modelin işleme hızı ve milimetre doğruluğu bu kayıtlardan hesaplanamaz.
