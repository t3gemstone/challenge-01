# Video çekim senaryosu (19 Aralık, kart randevusu sırasında)

Jüri yetkilisinin yanıtı: uzaktan T3-GEM-O1 oturumunda canlı çıktıları gösteren, kesintisiz ekran kaydı yeterli; kamera/ses arayüzü yerelde gösterilip aynı videoda kesmeden O1 çıktısı gösterilebilir.

## Hazırlık (kayıttan ÖNCE, kayıt dışında)
1. Kart randevusunu iki saat al. Kartta ilk kurulum yapılmış olsun: `sudo apt install ... && sudo reboot`.
2. `ses-anomali-v13.zip` ve `kart_video_demo.sh` kartın ana dizininde; paket açılmış: `unzip -o -q ses-anomali-v13.zip && cd ses-anomali && cp ../kart_video_demo.sh .`
3. Bir deneme çalıştır (kayıtsız): `bash kart_video_demo.sh --hizli`. Çıktıda `Offloaded Nodes - 56, Total Nodes - 56` satırını gör. Yoksa kayda başlama, bana yaz.
4. Bilgisayarda hazır tut: bir normal motor kliği (`Healthy_M1_1400.wav`) ve bir arızalı klip (`Ariza_b1f_00.wav`), ses oynatıcıda açık.
5. Terminal yazı boyutunu büyüt. Ekranda başka kişisel pencere/bildirim olmasın.

## Kayıt (tek parça, durdurmadan; 3-4 dakika)
1. Ekran kaydını başlat (`Win + Alt + R` ya da OBS). Sesli anlatım istersen mikrofonu aç.
2. **Yerel kısım (30 sn):** "Bu bir motor sesi, önce normal çalışan motor." Normal klibi çal. Sonra "Şimdi arızalı motor." Arızalı klibi çal.
3. **Kart kısmı:** PowerShell'de ssh ile karta bağlan. Karşılama ekranında `T3 lab board o1-01` yazısı görünsün.
4. `cd ses-anomali && bash kart_video_demo.sh` çalıştır. Her adımda Enter ile ilerle ve konuş:
   - Adım 1: "Normal sesler için skor eşiğin altında, normal."
   - Adım 2: "Arızalı seslerde skor eşiği aştı, anomali."
   - Adım 3: "141 kliplik jüri testinde AUC 0,99." `Offloaded Nodes - 56` satırı ekranda iken "YAMNet TIDL ile C7x hızlandırıcıda çalışıyor" de.
5. Çıktı bitince birkaç saniye ekranda tut, sonra kaydı durdur.

## Videoda söylenecekler (kısa)
- Proje: Ses ile makine arıza tespiti, yalnızca normal sesle eğitilmiş otoenkoder + YAMNet.
- Çıkarım O1 kartında, TIDL ile hızlandırıcıda.
- Sonuç: AUC 0,99, klip başına yaklaşık 120 ms.
- Not: model kartta da eğitilebiliyor (136 klip yaklaşık 4,5 dk).
