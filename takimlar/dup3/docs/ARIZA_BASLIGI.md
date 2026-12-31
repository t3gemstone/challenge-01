# Arızalı örnekle eğitilen gözetimli başlık (v14)

## Ne eklendi
Birleşik modele üçüncü bir bileşen eklendi: YAMNet embedding'i üzerinde lojistik regresyon ("arıza başlığı", `src/ariza_baslik.py`).
Normal ve **arızalı** kayıtlarla eğitilir. Skoru normal doğrulama kliplerinin ortalama ve %99'una göre ölçeklenir (1,0 üstü = arıza)
ve birleşik skora `max` ile katılır: `skor = max(otoenkoder oranı, YAMNet-kNN oranı, arıza başlığı oranı)`.
`SES_ARIZA=0` ile kapatılır (yalnızca normalle eğitilmiş iki bileşen kalır).

## Eğitim verisi
| Kaynak | Normal | Arızalı | Not |
|---|---|---|---|
| Hava kompresörü (Zenodo 12685116) | 60 klip | 230 klip | gerçek endüstriyel ortam |
| DC motor, mıknatıs ayrılması (Mendeley bxcnxfm94c) | 80 klip | 81 klip | akıllı telefon kaydı |
| Rulman (Mendeley n9y9c7xrz3) | 6 klip | 32 klip | sağlam klip sayısı çok az |
| Birleşik modelin normal embedding bankasından | 600 örnek | | motor normal kayıtları |

Test setindeki makinelerin (BLDC motor ve "motor pure sound" veri seti) arızalı kayıtları eğitimde **kullanılmadı**; test seti eğitimden ayrıdır.
Embedding dosyası: `training/veri/ariza_egitim_emb.npz`; üretim: `training/ariza_emb_cikar.py`; eğitim: `training/egit_ariza_baslik.py`.

## Sonuçlar (bilgisayarda CPU; kart doğrulaması en altta)
- Jüri test seti (141 klip, hiç görülmemiş makineler): başlık tek başına AUC 0,98 (kompresör, DC motor ve rulman arızalarıyla eğitilip motorda test edildi).
  Birleşik skorda AUC 0,9949, F1 0,9865: normal-sadece modelle aynı (başlık bu sette ek kazanç sağlamadı ama zarar da vermedi).
- IM-VACD (hiç görülmemiş telefon kayıtları, 64 normal + 48 arızalı): AUC 0,6833, değişmedi.
- Ayrılmış hiç görülmemiş makine denemesinde (bir makineyi dışarıda bırakıp diğerleriyle eğitme) gözetimli başlık tek başına bazı makinelerde
  iyi (DC 0,85; motor 0,58) bazılarında zayıf (rulman 0,13; kompresör 0,34); bu yüzden başlık tek karar verici değil, `max` ile
  mevcut dedektörlere **ek koruma** olarak eklendi.

## Kart doğrulaması (T3-GEM-O1, 19 Aralık 2026)
Kart o1-02, v14 paketi, `degerlendir.sh`, TIDL (C7x) açık, 56/56 düğüm: AUC 0,9955, F1 0,9911, precision 0,9823, recall 1,0, 7,84 fps, ortalama 127,6 ms, p95 231,5 ms. Arıza başlığının yüklendiği ayrıca doğrulandı. Normal-sadece modelin kart sonuçlarıyla (v13) aynı.

## Sınırlar (dürüst notlar)
- Arızalı örnekler yalnızca üç makineden; bunlar her arıza türünü kapsamaz. Yeni arıza türünde başlık yanılabilir, bu yüzden normal-sadece bileşenler korunur.
- Eski "hiç görülmemiş kompresör" sonuçları (`docs/KOMPRESOR_DENEYI.md`) başlıkla eğitimden önceki modele aittir; kompresör artık başlığın eğitim verisinde olduğu için yeni model için bağımsız test sayılmaz.
- Rulman normal klip sayısı çok az (6); bu kaynaktan normal sınıfa katkı küçüktür.
- Yeni bir makinede yerinde kalibrasyon (`kalibrasyon.sh`) yine önerilir.
