# Kartta eğitim (17 Aralık 2026, kart o1-01)

Eğitim betiği (`training/egit_birlesik.py`) kartın kendisinde çalıştırıldı: önce AE eğitilir, sonra YAMNet gömmeleri kartın C7x hızlandırıcısıyla (TIDL) çıkarılır ve kNN eşiği hesaplanır. Betik: `kart_egitim.sh`, veri: `egitim_verisi.zip` (aşağıdaki iki klasör).

| Eğitim seti | Klip | Kartta süre | Jüri paketi AUC (kart, TIDL) | F1 | Ortalama süre |
|---|---|---|---|---|---|
| `egitim_temel` (motor normalleri: PCB + telefon) | 136 | 261 sn | **0,9979** | 0,9737 | 42,6 ms |
| `egitim_genis` (+ kompresör normal_id_00/01 + DC motor onarılmış kayıtlar) | 394 | 704 sn | 0,9847 | 0,9737 | 108 ms |

- `model_kart/` = kartta eğitilen `temel` model. Bilgisayarda (CPU) aynı jüri yolunda: AUC 0,9979, F1 0,9528, precision 0,91, recall 1,00.
- Varsayılan `model/` : AUC 0,9955, F1 0,9911. AUC birincil metrik; `model_kart` AUC'de önde, F1'de geride. Sebep: kartta eğitimde doğrulama kümesi küçük (27 klip) olduğu için p99 eşiği sıkı çıktı (AE eşiği 0,20; varsayılanda 0,72) -> normallerin bir kısmı alarm veriyor. Canlı kullanımda `--marj` ile gevşetilebilir.
- Tek çalıştırma, tek tohum; farklar küçük, kesin üstünlük olarak yorumlanmamalı.

## Neden `genis` varsayılan yapılmadı
Hiç görülmemiş makinelerde ölçüldü (eğitimde yok): kompresör normal_id_02 + arızalar, rulman, IM-VACD (telefon kaydı).
| Test | `model` | geniş (+60 komp.) | geniş2 (+210 komp.) |
|---|---|---|---|
| Jüri paketi | 0,995 | 0,984 | 0,987 |
| Kompresör (görülmemiş dosya) | 0,896 | 0,657 | 0,833 |
| DC motor (görülmemiş devir + debonded) | 0,607 | 0,971 | 0,930 |
| Rulman (6 sağlam klip, çok oynak) | 0,979 | 0,958 | 0,630 |
| IM-VACD (telefon, hiç görülmemiş) | 0,683 | 0,179 | 0,077 |
Eklenen makinede kazanç var (DC motor), görülmemiş makinede garanti yok (IM-VACD'de AUC 0,5'in altı; farkı arızadan çok kayıt koşulları belirliyor olabilir).

## Arıza verisi ile eğitim denemesi
YAMNet gömmeleri üzerinde gözetimli sınıflandırıcı (normal + arıza), 4 makinede dosya bazlı bölmeyle: görülmemiş makinede kararsız (DC motor 0,63 -> 0,85, kompresör ve rulmanda kötüleşti); aynı makinede görülmemiş dosyada DC motor 0,85 -> 0,93, motor 0,90 -> 0,65. Tutarlı kazanç olmadığı için arızalı örnekler eğitime katılmadı; değerlendirmede ve model seçiminde kullanıldı.

## Veri bölme politikası
Test klipleri hiçbir zaman eğitimde kullanılmadı; bölme dosya/oturum bazında. Eğitim: motor normalleri, kompresör normal_id_00/01 (ilk yarılar), DC motor onarılmış kayıtlar (100/500/1000 rpm). Test: kompresör normal_id_02 + tüm arızalar, DC motor 200/750 rpm + debonded, rulman, IM-VACD.
