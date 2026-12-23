# Hızlandırıcı profili ve sıkıştırma denemeleri · 20 Aralık 2026

Teslim modeli v6, TIDL 16 bit. Soru: model C7x/MMA'da daha az sürede, aynı kararlarla çalışabilir mi? Bütün sayılar [`sonuclar.json`](sonuclar.json) ve [`katman_profili_16bit.csv`](katman_profili_16bit.csv) dosyalarında.

## Süre nereye gidiyor?

Kartta `debug_level 1` ile alınan katman profili (`kart_aday.py --debug 1`). 16 bit ağın 144 TIDL katmanı toplam 18,54 milyon C7x çevrimi harcıyor; model süresi 20 ms.

| TIDL katmanı | ONNX düğümü | Şekil | Çevrim | Pay |
|---|---|---|---:|---:|
| 125 | `features.15` depthwise 5×5 | 960 kanal, 4×2 | 4,57 M | %24,7 |
| 112 | `features.14` depthwise 5×5 | 960 kanal, 4×2 | 4,57 M | %24,7 |
| 100 | `features.13` depthwise 5×5, adım 2 | 672 kanal, 8×4 → 4×2 | 3,07 M | %16,6 |
| 33, 24, 16 | `features.4-6` depthwise 5×5 | 72–120 kanal, 16×7 | 1,53 M | %8,3 |
| diğer 138 katman | | | 4,80 M | %25,9 |

Ağ pencere başına 35,5 milyon MAC yapıyor. İlk üç katmanın payı bunun %1,5'i (518 bin MAC), ama süresinin %66'sı. Uzamsal boyutu 4×2'ye inmiş, kanal sayısı yüksek 5×5 depthwise evrişimler MMA'yı verimli kullanmıyor.

## Kural (deneylerden önce yazıldı)

Kontrol kümesi: `kal-v6`'nın 1.035 klibinden klip başına bir pencere (`kontrol_hazirla.py`); TIDL kalibrasyon girdilerinden bağımsız. Test paketi kullanılmadı.

1. PC emülasyonunda (`nicemle.py`) 0,9 eşiğinde 16 bit TIDL ile pencere kararlarının en az %99'u aynı olmalı.
2. Kartta (`kart_aday.py`): kilitlenme olmamalı, model süresi en az 1,5 kat kısalmalı.
3. Sağlanırsa `kal-v6` klip sonuçları ve test paketi yeniden ölçülür; sağlanmazsa 16 bit kalır.

## Sonuçlar

| Aday | Ne denendi | Emülasyonda 16 bit ile karar uyumu | Kartta model süresi | Sonuç |
|---|---|---:|---:|---|
| **Teslim** | 16 bit, 32 örnek, 5 tur | %100 | **19,98 ms** | 20.000 çıkarım sorunsuz |
| T16 | 16 bit, girdi eksenleri takaslı (`transpoze.py`, çıktı matematiksel olarak aynı) | %100 | 19,63 ms | %2 kazanç, kullanılmadı |
| önceki 8 bit | 8 bit, 32 örnek, 5 tur (`96f12a3`) | 64'te 40 (float ile) | 5,59 ms | C7x yanıt vermez oldu |
| D1 | 8 bit, 20 örnek, 10 tur | %95,1 | — | kural 1 |
| D1b | 8 bit, 50 örnek, 50 tur | %97,1 | — | kural 1 |
| D2 | 8 bit, aktivasyon/ağırlık kırpma, bias kalibrasyonu, kanal başına (`accuracy_level 9`) | %96,1 | — | kural 1 |
| D3 | D2 + asimetrik kanal başına ölçek | %55,2 | — | çöktü |
| D4 | 8 bit, otomatik karışık hassasiyet (`mixed_precision_factor 1.2`) | — | — | derleme ağ üretmedi |
| D5 | 8 bit; SE blokları, ilk ve son katmanlar 16 bit | %55,2 | — | çöktü |
| D6a | 16 bit; yalnız 6 pahalı depthwise blok 8 bit | **%99,3** | — | kartta açılmadı (C7x düğüm oluşturma hatası) |
| D6b | D6a + aynı blokların genişletme evrişimi 8 bit | **%99,2** | **7,79 ms** | ardından 16 bit ağ yüklenince C7x yanıtsız (2/2) |

Sıkıştırma rehberindeki diğer yöntemler denenmedi: FP16 C7x'te yok (karşılığı zaten kullanılan 16 bit sabit nokta); ONNX'te BatchNorm yok, katlanmış; dinamik INT8 yalnız CPU'da işe yarar; ağırlık budama, SVD ve 4 bit TIDL'de hız getirmez. QAT için TI'ın araç zinciri belgelerde TDA4VM'e özgü; bir günde güvenle tamamlanamazdı.

**Karar.** 16 bit kaldı. Yalnız pahalı depthwise blokları 8 bite indirmek (D6b) kararları korudu ve modeli **2,6 kat** hızlandırdı. Ama aynı çekirdek yazılımında ardından başka bir ağ yüklendiğinde C7x iki denemede de yanıtsız kaldı. Jüri kartı birden fazla ağ çalıştıracağı için bu risk alınmadı. Tam 8 bitte kalibrasyon turunu 5'ten 50'ye çıkarmak uyumu %95'ten %97'ye taşıdı, %99'a ulaşmadı.

**Sonraki adım.** Profil, darboğazın 5×5 depthwise katmanlar olduğunu gösteriyor. Son bloklarda 3×3 çekirdekli bir öğrenci ağı ya da bu blokların QAT ile 8 bit eğitilmesi, hızı karışık hassasiyetin riski olmadan getirebilir.

## Yeniden üretme

TIDL araçları: `derleme/Dockerfile` (edgeai-tidl-tools 11_00_06_00, AM67A). Çalışma dizininde model, `kalibrasyon_v6.npy` ve `kontrol_kalv6.npz` olmalı.

```bash
python kontrol_hazirla.py <takim_dizini> <kal-v6 dizini> kontrol_kalv6.npz      # laptop
python3 nicemle.py float
python3 nicemle.py derle --ad d0_16bit --bit 16 --kare 32 --tur 5 && python3 nicemle.py dogrula --ad d0_16bit
python3 nicemle.py derle --ad D1b --bit 8 --kare 50 --tur 50
python3 nicemle.py derle --ad D6b --bit 8 --kare 20 --tur 10 --ayar "$(python3 karisik_liste.py v6_mn10_son.onnx dwgen)"
python3 nicemle.py dogrula --ad D6b && python karsilastir.py D1b D6b
# kartta, tek TIDL süreci açıkken (iki süreç aynı anda C7x'e bağlanınca da kilitlenme görüldü):
sudo bash -c 'source /opt/t3-edgeai-env && python3 kart_aday.py model.onnx D6b kontrol_kalv6.npz D6b --kal kalibrasyon_v6.npy'
```

D2: `--ayar '{"accuracy_level":9,"advanced_options:activation_clipping":1,"advanced_options:weight_clipping":1,"advanced_options:bias_calibration":1,"advanced_options:channel_wise_quantization":1}'`. D3'te buna `"advanced_options:quantization_scale_type":4`, D4'te yalnız `{"advanced_options:mixed_precision_factor":1.2}`. Aynı seçenekler teslim derlemesine `AYAR='{...}' bash derleme/derle.sh model.onnx 8` ile de verilebilir.
