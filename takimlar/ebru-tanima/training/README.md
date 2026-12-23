# training/

| Dosya | Ne işe yarar | Nerede çalıştı |
|---|---|---|
| `ebru_indir.py` | Wikimedia Commons'taki ebru kategorilerinden görselleri ve lisans bilgilerini indirir, türe göre ön ayırır | Windows, Python 3.13 |
| `met_indir.py` | The Met Open Access (CC0) İslam Sanatı bölümünden ebrulu eserleri indirir | Windows |
| `harvard_indir.py` | Harvard Art Museums API'sinden ebrulu eserleri indirir. API anahtarı `HARVARD_API_KEY` ortam değişkeninden okunur, repoda yoktur. Görseller yalnızca ticari olmayan eğitim amacıyla kullanıldı, paylaşılmaz | Windows |
| `etiketle.py` | Görselleri tek tek gösterip klavyeyle sınıf klasörlerine taşıyan elle etiketleme aracı | Windows |
| `egit.py` | MobileNetV2 transfer öğrenme, gruba duyarlı bölme, test raporu ve ONNX'e dönüştürme | Linux, TensorFlow/Keras, CPU |
| `tidl_derle.py` | ONNX modelini TIDL hızlandırıcısı için derler ve nicemler (16 bit kullanıldı, çıktı `model/tidl/`) | x86 Ubuntu, Python 3.10, TI edgeai-tidl-tools 11_00_08_00, SOC=am67a |
| `tidl_dogruluk_pc.py` | Derlenmiş modelin doğruluğunu TIDL benzetimiyle (emulation) CPU sonucuyla karşılaştırır | aynı ortam |
| `rapor.txt`, `karisiklik_matrisi.png` | v1 modelinin test sonuçları | |

Eğitim verisi bu klasörde yoktur; niteliği ana README'nin "Model" başlığındadır.
