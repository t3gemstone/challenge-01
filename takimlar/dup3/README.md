# Ses ile makine arıza tespiti (T3 Gemstone Challenge · Edge AI)

Bir motorun ya da fanın sesinden "arızalı mı, normal mi" kararını, T3 Gemstone O1 kartı üzerinde, internetsiz ve TIDL (C7x) hızlandırıcısı ile veren model.

## Problem ve kullanım senaryosu

Fabrika ve atölyelerde motor, fan ve kompresör arızaları genellikle önce sesten fark edilir; sürekli dinleyen bir kişi ya da bulut bağlantısı gerekmeden, makinenin yanındaki küçük bir kartın sesi dinleyip "bu makine normal sesinden saptı" demesi istenir. Çıkarımın uçta (kartta) yapılması üç nedenle önemlidir: ses verisi makineden dışarı çıkmaz, ağ kesintisinden etkilenmez ve karar gecikmesi düşüktür (kartta 10 sn'lik klip ~123 ms'de işlenir).

Ana dedektörler yalnızca **normal** çalışma sesiyle öğrenir (normalden sapma anomali sayılır). Buna ek olarak başka makinelerin **arızalı** kayıtlarıyla da eğitilmiş küçük bir gözetimli bileşen (arıza başlığı) skora katılır. Sistem dışarıya tek bir skor ve tek bir eşik verir.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S), uzaktan erişimli kartlarda denendi.
- **Ses girişi:** Değerlendirmede ve demo videosunda `test-seti/` içindeki 16 kHz mono WAV klipleri kartta çalıştırılır. Canlı mod (`src/infer.py --canli`, USB mikrofon) yazıldı ve mikrofon yerine akıtılan kayıtla denendi; gerçek mikrofonla henüz denenmedi.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Kurulum tamamlandıktan sonra uygulama internet olmadan çalışır.

```bash
# Kurulum: requirements.txt (numpy==1.26.4) ve apt.txt (python3-scipy) olcum/calistir.py kurulum aşamasında kurulur.
# onnxruntime bilerek requirements.txt'te yok: kartın TIDL destekli t3-onnxruntime paketi kullanılır.

# Tek dosya
python3 src/infer.py --wav kayit.wav

# test-seti/ ile değerlendirme (repo kök dizininden)
sudo python3 olcum/calistir.py --takim dup3
```

`degerlendir.sh`, `src/degerlendir.py` ile test setini işler ve `sonuc.json` yazar. TIDL, `model/emb/tidl/` klasörü ve TIDL destekli onnxruntime varsa kendiliğinden açılır; açılamazsa kod otomatik CPU'ya düşer (sonuç aynı, daha yavaş). `SES_TIDL=0` TIDL'i, `SES_ARIZA=0` arıza başlığını, `SES_KADEME=0` kademeli kararı kapatır.

## Model

- **Mimari:** Üç bileşen, tek skor.
  1. **Kendi otoenkoderimiz:** 16 kHz sesten log-mel (n_fft 1024, hop 512, 64 mel), art arda 5 çerçeve = 320 sayı; 320→128→64→16→64→128→320 (~101 bin parametre). Skor = yeniden oluşturma hatası.
  2. **YAMNet + kNN:** 1024 boyutlu gömme (embedding), normal kayıtların gömmelerine kosinüs uzaklığı.
  3. **Arıza başlığı:** Aynı YAMNet gömmesi üzerinde lojistik regresyon; normal ve **arızalı** örneklerle eğitildi.
  Her skor kendi eşiğine (normal doğrulama kliplerinin %99'u) bölünür, birleşik skor üçünün maksimumudur; 1,0'ın üstü "anomali". Kademeli karar: otoenkoder oranı 0,5'in altında ya da 2,0'ın üstündeyse YAMNet hiç çalıştırılmaz (test setinde doğruluk değişmedi, YAMNet klibin ~%69'unda atlandı).
- **Model biçimi:** ONNX (YAMNet, otoenkoder) ve NumPy (`.npz`); TIDL için derlenmiş dosyalar `model/emb/tidl/`.
- **Model dosyaları:** `model/` altında depoda. (`model_int8/`, `model_kart/`, `model_gurultu/` deney sürümleridir.)
- **Görev türü:** Ses anomali (arıza) tespiti, ikili sınıflandırma.
- **Başarım metriği ve gerekçesi:** **AUC**; eşikten bağımsızdır, normal–arıza ayrımını ölçer ve sınıflar dengesiz olduğunda (30 normal, 111 arıza) güvenilirdir. Ek olarak F1, precision, recall, accuracy raporlanır.
- **Eğitim verisi:** Otoenkoder ve YAMNet-kNN yalnızca normal kayıtlarla eğitildi (PdM BLDC motorun sağlam kayıtları, "Motor pure sound" setinin normal klipleri). Arıza başlığı normal ve arızalı kayıtlarla eğitildi: hava kompresörü (Zenodo 12685116; 60 normal, 230 arızalı), fırçalı DC motor (Mendeley bxcnxfm94c; 80 normal, 81 arızalı), rulman (Mendeley n9y9c7xrz3; 6 normal, 32 arızalı). Bu üç setten yalnızca YAMNet gömmeleri depoya konuldu (`training/veri/ariza_egitim_emb.npz`); ses dosyaları konmadı. Kaynaklar ve lisanslar: `docs/VERI_KAYNAKLARI.md`. Hiçbir ses sentetik değildir.
- **Test verisi:** `test-seti/ses/`: 141 klip (30 normal, 111 arıza), 16 kHz mono WAV. Kaynakları: PdM BLDC motor seti (6 sağlam kayıt; Propeller M1/M2 ve Bearing M4 arızalı kayıtlar) ve "Motor pure sound" seti (normal klip 22–29; üç arıza türü b1/b2/b3, üç mikrofon konumu). Biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats). Test klipleri eğitime girmedi: normal kayıtlarda ayrı klipler/kayıtlar, test setindeki makinelerin arızalı kayıtları ise yalnızca test setinde kullanıldı. Arıza başlığının eğitim verisi tamamen farklı makinelerdendir.
- **Eğitim süreci:** Eğitim CPU'da birkaç dakika sürer (saf NumPy; kartta da çalışır: 136 klip 261 sn, 394 klip 704 sn, `kart_egitim.sh`). Betikler `training/` altındadır.
- **Hızlandırıcıya derleme:** YAMNet'in CNN gövdesi TI `tidl_tools` 11_00_06_00 ile 8 bit olarak derlendi (`training/` ve `docs/TIDL_PLAN.md`); derlenmiş dosyalar `model/emb/tidl/` içindedir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** YAMNet CNN gövdesi (56 düğümün 56'sı) C7x / TIDL üzerinde; log-mel çıkarımı, otoenkoder, kNN skoru ve arıza başlığı CPU'da.
- **Hazır model kullanıldıysa:** YAMNet (Google), Apache-2.0. ONNX: <https://huggingface.co/audiomagic/yamnet-onnx> (`yamnet.onnx`, 16.093.355 bayt), SHA256 `d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e`. Dosya `model/emb/` altında depoda bulunur.

## Sonuçlar

`olcum/calistir.py` ile T3-GEM-O1 kartında (o1-10, 20 Aralık 2026), `test-seti/` üzerinde, 141 klip:

| | TIDL (C7x) açık | Yalnızca CPU |
|---|---|---|
| AUC | 0,9955 | 0,9949 |
| F1 | 0,9911 | 0,9865 |
| FPS | 8,13 | 2,9 |
| Gecikme ortalama (ms) | 122,93 | 344 |

Aynı kartta `degerlendir.sh` doğrudan çalıştırıldığında: AUC 0,9955, F1 0,9911, precision 0,9823, recall 1,0, 8,13 fps, ortalama 122,93 ms, p95 215,56 ms; 56 düğümün 56'sı TIDL'e aktarıldı. CPU sütunu, TIDL'siz (CPU'ya düşmüş) çalışmadan alındı.

TIDL ile hız yaklaşık 2,8 kat artar; doğruluk aynı düzeydedir (TIDL'in 8 bit hesabı gömmeleri çok az değiştirir). Kademeli karar ve YAMNet önbelleği gibi ek hız yöntemleri `docs/` altında anlatılmıştır.

**Sınırlar (dürüst not):**
- Test seti küçüktür ve arıza tipleri iki veri setinden gelir; sonuçlar bu test setine aittir.
- Arıza başlığı jüri test setinde ek kazanç sağlamadı (başlıksız ve başlıklı AUC 0,9949, CPU); zarar da vermedi. Gözetimli bileşen tek başına yeterli değil: az sayıda makinenin arıza verisiyle eğitilen başlık, görülmemiş makinede AUC olarak iyi (~0,98) ama sabit eşikte yeterli F1 vermedi. Bu yüzden tek karar verici değil, `max` ile eklenen ek koruma olarak kullanıldı. Ayrıntı: `docs/ARIZA_BASLIGI.md`.
- Test setinde kaçırılan/sınırda kalan arızalar var (ör. `Bearing_M4_1700` normal skorlanır, `Propeller_M2_1550` eşiğe çok yakındır).
- Eğitimde hiç görülmemiş mikrofon/ortamda (telefon kayıtları, IM-VACD) AUC düşer (0,68); yeni ortamda normal sesle kalibrasyon önerilir (`kalibrasyon.sh`).
- Anlık gürültüler tek başına alarm verebilir; `src/infer.py --ardisik N` bunu bastırır.

## Demo videosu

YouTube (liste dışı): https://youtu.be/9qJkTFHxNJ4

Kesintisiz ekran kaydı; T3-GEM-O1 kartında (uzak oturum) `kart_video_demo.sh` çalıştırılır: normal ve arızalı klipler kartta sınıflandırılır, TIDL (C7x) çalıştığı görünür, sonda 141 klipli jüri testi özeti (AUC, F1, fps, gecikme) gelir. Kullanılan klipler `test-seti/` içindedir ve eğitimde kullanılmamıştır.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): model denemelerinin tasarımı ve analizi, kod yazımı, kart oturumlarında komut ve hata ayıklama desteği, belge ve README yazımı. Eğitim ve ölçümler kartta ve bilgisayarlarda gerçekten çalıştırılıp doğrulanmıştır.

## Takım ve lisans

- **Takım:** dup3
- **Takım Kaptanı:** h-kerimsahin
- **Üyeler:** h-kerimsahin, ahsenur, Setunya, CelineCansel, yalcinemik
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - YAMNet (Google), Apache-2.0, ONNX dönüşümü: audiomagic/yamnet-onnx (Hugging Face).
  - Brushless DC Motor sound dataset for PdM, R. S. Prieto Estacio (2023), Mendeley Data V1, DOI 10.17632/j4yr5fmhv4.1, CC BY 4.0.
  - Motor pure sound signal and real industrial environment noise sound signal samples, Mendeley Data V1, DOI 10.17632/9dpmkgpncw.1, CC BY 4.0.
  - Sound database of Industrial Machine for Audio Anomaly Detection (v2), K. B. T. Shaikh, N. P. Jawarkar, V. Ahmed, Zenodo, DOI 10.5281/zenodo.12685116, CC BY 4.0.
  - A Smartphone-Based Acoustic Dataset for Permanent Magnet Debonding Diagnosis in Brushed DC Motor, M. Zhilevski, N. Yordanov, Mendeley Data V2, DOI 10.17632/bxcnxfm94c.2, CC BY 4.0.
  - Sound Datasets of a Rolling Element Bearing under Various Operating Conditions, A. Ait Ben Ahmed (2023), Mendeley Data, DOI 10.17632/n9y9c7xrz3.1, CC BY 4.0.
  - Kütüphaneler: NumPy (BSD-3), SciPy (BSD-3), ONNX Runtime (MIT; kartta TI'ın TIDL destekli derlemesi), scikit-learn (BSD-3, yalnızca arıza başlığı eğitiminde).
  - Veri değişiklikleri: 16 kHz mono'ya çevirme, 10 sn'lik kliplere bölme, YAMNet gömmesi çıkarma.
