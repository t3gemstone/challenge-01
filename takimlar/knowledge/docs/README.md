# Ölçüm ve yayın dosyaları

[17 Aralık kart ölçümleri](olcum.md) teslim modeli v3'ün (`6c861e2`) ve önceki adayların O1 sonuçlarını içerir. [Klip atıfları](atiflar.csv) · [Sürüm ve dosya özetleri](surum.md) · [Saha ölçümü ve kazanç deneyi](saha.md) · [20 Aralık kart çıktıları: jüri provası, güven aralığı, saatlik yanlış alarm, kablosuz mikrofonla canlı deneme](kart_olcumu_20261220/README.md). Düzenek fotoğrafı henüz eklenmedi.

### 17 Aralık · Test kliplerinin kimliği

410 WAV dosyasının tamamı [atıf tablosu](atiflar.csv) ve [klip bilgisi](../test-seti/bilgi.csv) ile birebir eşleşir. `training/test_seti_yeniden.py` her klibi atıf tablosundaki özgün kayıt ve başlangıç saniyesinden yeniden yazar; 410 klibin hepsi bayt bayt aynı çıktı. İnsan dinlemesi bekleniyor; bu teknik kontrol tek başına paylaşım izni sağlamaz. Dinleme sonrasında klip listesi değişirse yeni sürüm oluşturup yeniden ölçün.

## Teslim kanıtları

| Kanıt | Önerilen dosya | İçerik |
|---|---|---|
| Düzenek | `duzenek.jpg` | O1, bağlantılar, USB mikrofon ve ekran aynı karede |
| Veri | `atiflar.csv` | Paket yolu, özgün kayıt kimliği ve zaman aralığı, eser, üretici, bağlantı, lisans ve yapılan değişiklik |
| Tekrar üretim | `surum.md` | Commit, model ve iki BIN özeti, paket özeti, OS, SDK, mikrofon, komut |
| Sonuç | `olcum.md` | Aşağıdaki tablolar, koşu tarihleri ve sınırlamalar |

## Sonuç tablosu

| Ölçüm (commit `6c861e2`, O1) | CPU (4 iş parçacığı) | TIDL | Kaynağı |
|---|---|---|---|
| İşlenen klip ve sınıf dağılımı | 410 (176 / 234) | 410 (176 / 234) | `ornek_sayisi` ve `ek_metrikler` |
| Klip F1, kesinlik, duyarlılık, yanlış alarm oranı | 0,940 · 0,948 · 0,932 · %3,8 | 0,940 · 0,948 · 0,932 · %3,8 | `sonuc.json` |
| TP / FN / FP / TN | 164 / 12 / 9 / 225 | 164 / 12 / 9 / 225 | Çalışma günlüğünün son satırı veya tahminler |
| İlk alarm ortancası (s) | 2,0 | 2,0 | `ilk_alarm_sn_ortanca`, −1 ise yakalama yok |
| Ortalama / p95 süre (ms), pencere/s | 61,1 / 62,0 · 16,4 | 30,9 / 31,2 · 32,4 | `gecikme_ort_ms`, `gecikme_p95_ms`, `fps` |
| Model süresi ve CPU payı | 50,2 ms · %42,1 | 20,0 ms · %2,1 | `hiz_olcum.json`, sentetik giriş |

`—` ölçülmedi demektir. Aynı model ve test listesi kullanılmalı. Pencere başına hesaplama süresi ilk alarm süresinden farklıdır. Yanlış alarm oranı negatif klipler içindeki paydır, saat başına alarm sayısı olarak yorumlanamaz.

## Kaynak tablosu

`tahminler.json` ve `bilgi.csv` dosyalarını `dosya` alanıyla birebir eşleyin. Eşleşmeyen kayıt varsa önce paketi düzeltin. Her kaynak için satırı tekrarlayın.

| Kaynak | Pozitif adet | Yakalanan | Negatif adet | Yanlış alarm | Eğitimle ortak saha veya cihaz |
|---|---:|---:|---:|---:|---|
| DroneNoise, DJI Mini 3 Pro | 10 | 10 | 0 | — | Drone tipi eğitimde yok; saha ve mikrofonlar eğitimdeki diğer dronelarla ortak. 10 klip 3 uçuş olayından |
| Kielce, Łapalice | 62 | 62 | 0 | — | Saha ve dört drone eğitimde yok; aynı kayıt cihazı modeli. 62 klip 31 oturumdan |
| ITU ARIS | 25 | 25 | 6 | 0 | Aynı saha ve mikrofon, farklı zaman aralığı |
| DDL Surrey | 19 | 18 | 0 | — | Aynı veri setinin farklı oturumları |
| DJI Flip | 32 | 30 | 29 | 6 | Aynı dizi ve saha, farklı uçuş günleri. Yanlış alarmların hepsi gerçek arka plan kliplerinde (6 / 12; `arka-09` 3/4, `arka-11` 3/3); hoparlör kayıtlarında 0 / 17 |
| Svanström | 28 | 19 | 46 | 0 | Yok, eğitimde hiç kullanılmadı |
| FSD50K (6 gündelik ses grubu) | 0 | — | 153 | 3 | Yok: test kayıtçıları eğitimde değil |

Bir sınıf yoksa ilgili oranı boş bırakın. Kaynaklar arasındaki farkları yorumlarken az sayıdaki örnekleri ve aynı oturumdan gelen klipleri belirtin.

## Yayın kontrolü

- [ ] Video ve fotoğraflarda yüz, ekran bildirimleri, kişisel yol, ağ adresi ve cihaz kimliği görünmüyor.
- [ ] Seslerde izinsiz konuşma, atıf tablosunda eksik eser veya yanlış dosya eşlemesi yok.
- [ ] README sonuçları yalnız teslim sürümünden. Video bağlantısı oturum açmadan denenmiş.
- [ ] Ham eğitim arşivleri, özel yazışmalar, video taslakları ve başvuru makbuzu Git dışında.
