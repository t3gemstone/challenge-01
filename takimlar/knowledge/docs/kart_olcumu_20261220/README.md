# 20 Aralık 2026 · O1 ölçümleri (model v6)

Tüm dosyalar fiziksel O1'de, internetsiz, teslim modeli v6 (16 bit TIDL, karar 2 s / 0,90) ile üretildi. Kartın ortamı: [ortam.txt](ortam.txt).

## İki temiz klon jüri provası (`1d42ef9`)

Kartta yerel bir git deposundan iki kez temiz klon alındı. Her klonda sırasıyla `olcum/kontrol.py`, `training/paket_kontrol.py`, `src/kart_testi.sh --on-kontrol` ve `olcum/calistir.py` çalıştı; `calistir.py` ağ kapalıyken (`unshare --net`).

| Koşu | kontrol / paket / ön kontrol | `calistir.py` | F1 | Pencere başına ort. / p95 | Pencere/s | `tidl_aktif` |
|---|---|---|---:|---:|---:|---:|
| [prova-1](prova-1/) | 0 / 0 / 0 | başarılı | 0,9345 | 27,36 / 27,51 ms | 36,55 | 1 |
| [prova-2](prova-2/) | 0 / 0 / 0 | başarılı | 0,9345 | 27,36 / 27,53 ms | 36,54 | 1 |

Klonlarda commit dışı değişiklik yok. İki koşunun `tahminler.json` dosyası, 19 Aralık'taki v6 provasıyla (`9a10e28`) bayt bayt aynı: SHA-256 `c533aa30d61019ba0d0cc8de340519e13ab0c580284992784d37777fa86991dd`. Aradaki log-mel hızlandırması kararları değiştirmedi; pencere başına süre 30,7 ms'den 27,4 ms'ye indi.

## Hız (`src/hiz_olcum.py`, sentetik girdi, prova-1'in ön kontrolü)

| Arka uç | Model ort. / p95 | Log-mel dahil | Pencere başına CPU zamanı | CPU payı |
|---|---:|---:|---:|---:|
| CPU, 1 iş parçacığı | 81,37 / 82,32 ms | 88,25 ms | 88,06 ms | %17,6 |
| CPU, 4 iş parçacığı | 54,50 / 102,57 ms | 61,38 ms | 205,65 ms | %41,1 |
| TIDL 16 bit | 19,79 / 19,88 ms | 26,67 ms | 7,67 ms | %1,5 |

Log-mel (NumPy, CPU) ortalama 6,88 ms, p95 7,19 ms; 19 Aralık'ta 9,87 ms'ydi. prova-2'de TIDL 19,77 / 19,86 ms, log-mel dahil 26,50 ms. Dört iş parçacıklı CPU'nun p95'i koşudan koşuya değişiyor: prova-1'de 102,57 ms, prova-2'de 49,63 ms.

## Güven aralığı · [guven_araligi.json](guven_araligi.json)

`python training/guven_araligi.py docs/kart_olcumu_20261220/prova-1/tahminler.json`: 10.000 bootstrap örneği. Klip ve oturum düzeyinde (204 oturum) yeniden örnekleme.

| | Nokta | Klip düzeyinde %95 | Oturum düzeyinde %95 |
|---|---:|---:|---:|
| F1 | 0,9345 | 0,905–0,960 | 0,894–0,970 |
| Duyarlılık | 0,9318 | 0,891–0,966 | 0,883–0,980 |
| Yanlış alarm oranı | 0,047 | 0,022–0,076 | 0,015–0,090 |

## Kesintisiz akışta saatlik yanlış alarm · [özet](negatif_akis_ozet.json) · [dinle.py raporu](negatif_akis_rapor.json)

Test paketinin 234 drone olmayan klibi ([sıra](negatif_akis.wav.liste)) art arda tek WAV yapıldı: 2.340 s, 4.680 pencere. Kartta TIDL ile işlendi:

```bash
cd takimlar/knowledge
python3 training/negatif_akis.py birlestir test-seti /tmp/negatif_akis.wav
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/dinle.py --wav /tmp/negatif_akis.wav --hizli --drone-yok --rapor /tmp/negatif_akis_rapor.json'
python training/negatif_akis.py ozet /tmp/negatif_akis_rapor.json /tmp/negatif_akis.wav.liste
```

Bu koşu log-mel hızlandırmasından önceki kodla (`9a10e28`) yapıldı. Karar aynı; yalnız süre farklı.

- **Alarm:** 15 alarm başlangıcı, 11 farklı klipte; toplam alarm süresi 17,5 s. **Saatte 23,1**, Poisson %95 aralığı 12,9–38,1.
- **Kaynağa göre:**
  - Flip arka plan: 4,8 dakikada 9 alarm.
  - Svanström helikopteri: 7,7 dakikada 2 alarm.
  - FSD50K: 25,5 dakikada 4 alarm (motor ve makine 3, taşıt 1), saatte 9,4.
  - ITU: 1,0 dakikada 0 alarm.
- **Süre:** Pencere başına ortalama 30,68 ms, p95 32,46 ms. Tampon taşması ve 500 ms bütçe aşımı yok.
- **Sessiz pencereler:** 51 pencere tamamen sıfır; bazı klipler sayısal sessizlik içeriyor. `dinle.py` bunu mikrofon kopması sayıp `yanlis_alarm_saat` alanını boş bıraktığı için oran `negatif_akis.py` ile alarm başlangıçlarından hesaplandı.

Klipler art arda eklendiği için bu ölçüm sürekli bir saha kaydı yerine geçmez. Zor negatifler (Flip arka planı, helikopter) akışta gerçek kullanımdakinden fazla.

## Kablosuz mikrofonla canlı deneme · [pencere kaydı](canli_mikrofon_akis.csv)

Kablosuz yaka mikrofonunun alıcısı O1'in USB-C girişinde; telefon hoparlöründen çalınan drone videoları, 605 s tek oturum, `dinle.py --arayuz --cihaz plughw:1,0`. Pencere başına ortalama 28,1 ms, p95 28,9 ms, taşma yok. 25 alarm olayı; vericinin gürültü engellemesi ve alıcının otomatik kazancı kapatıldıktan sonra en uzun kesintisiz alarm 4,5 s'den 13 s'ye çıktı. Kurulum, tablo ve sınırlar: [saha.md](../saha.md#20-aralık--kablosuz-mikrofonla-canlı-deneme).

## Hızlandırıcı profili ve sıkıştırma denemeleri

[derleme/deneyler/](../../derleme/deneyler/README.md): katman profili, 8 bit ve karışık hassasiyet adayları, kart sonuçları ve karar.
