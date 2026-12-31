# Yeni makine testi: hava kompresörü (13 Aralık 2026)
Veri: normal_id_00/01 (toplam ~2 saat) ve 16 arıza durumu (anomaly_id_*; id_03,10,13,16,19 ve normal_id_02-04 indirilemedi). Kayıtlar 10 sn'lik kliplere bölündü
(normal: her dosyadan 60, ilk 30'u kalibrasyon, son 30'u test; arıza: 230 klip). Model hiç kompresör görmedi.

| Model | AUC | Not |
|---|---|---|
| Kompresör normaliyle kalibre (60 klip = 10 dk, eğitim 10 sn) | **1.000** | eşik x1.0'da 24/60 yanlış alarm; x1.5'te 0 yanlış alarm, 0 kaçan arıza |
| Varsayılan `model` (motor verisiyle eğitilmiş, kalibrasyonsuz) | 0.834 | |
| `model_gurultu` (kalibrasyonsuz) | 0.443 | motor normaline göre ayarlı |

Normal skor (eşiğe oranla): ort 1.00, max 1.41. Arıza skoru: min 1.86, medyan 2.91. Sonuç: yeni makinede **yerinde kalibrasyon şart ve yeterli**.

Gözetimli (normal+arıza ile eğitilen) yöntemle karşılaştırma (YAMNet embedding'leri, her arıza durumu sırayla dışarıda bırakıldı):
anomali yöntemi ort. AUC 0.999 (en kötü 0.993); gözetimli 0.993 (en kötü 0.958). Arızalı örnek kullanmak kazanç sağlamadı.
Not: tek makine, tek kayıt oturumu; genellemeyi garanti etmez.
