# Tekrar üretim kaydı · teslim sürümü

| Bileşen | Değer |
|---|---|
| Model sürümü | v6 (`v6_mn10`, son ağırlık), 19 Aralık 2026 |
| Model | `model/drone_mn10.onnx` SHA-256 `3c2f2fd8bf002dc9ca0d7fd6aad3407d8f8e6d31f55a1434f3fe63a12b90fc9a` |
| TIDL ağ | `model/artifacts/subgraph_0_tidl_net.bin` SHA-256 `193d14f1576388b6c61aea01390340318202b2152070565500ffac5eeb0037e5` |
| TIDL G/Ç | `model/artifacts/subgraph_0_tidl_io_1.bin` SHA-256 `36df252f7949b18c3cb3b1da06499f10c9b1d5e54e194415651c200b8d898299` |
| Karar | `src/cikarim.py`: `ESIK = 0.90`, `ORTALAMA_SN = 2.0` |
| Test paketi | 410 klip (176 drone, 234 drone yok); `training/test_seti_yeniden.py` ile 410/410 bayt bayt yeniden üretildi |
| Kart | T3 Gemstone O1, Gemstone OS Minimal v2026.3, Ubuntu 22.04.5, Linux 6.12.24-ti |
| Edge AI | `t3-gem-o1-edgeai` 11.0-3, SDK 11_00_00, ONNX Runtime 1.15.0 (TIDLExecutionProvider), NumPy 1.26.4 |
| Derleme | TI edgeai-tidl-tools 11_00_06_00 (Docker), 16 bit, 64 kalibrasyon girdisi |
| Eğitim | Python 3.12, PyTorch 2.7.1+cu118, RTX 3050 Laptop 4 GB; ONNX dışa aktarma Python 3.11, onnx 1.18.0, onnxsim 0.4.36 |
| Mikrofon | Henüz denenmedi |

Önceki teslim modeli v3a'nın özetleri [eğitim kaydında](../training/README.md). Eski commit kimlikleri özel geliştirme geçmişindeki deneyleri tanımlar. Teslim fork'unda bu kimlikler bulunmayabilir. Güncel paket yukarıdaki dosya özetleriyle doğrulanabilir.

## Jüri provası (kartta, internetsiz, temiz klon)

```bash
git clone --branch main <repo> repo && cd repo
python3 olcum/kontrol.py --takim knowledge
python3 takimlar/knowledge/training/paket_kontrol.py
sudo bash takimlar/knowledge/src/kart_testi.sh --on-kontrol
sudo python3 olcum/calistir.py --takim knowledge
# CPU karşılaştırması
sudo bash -c 'source /opt/t3-edgeai-env && cd takimlar/knowledge && CPU_IS_PARCACIGI=4 python3 src/degerlendir.py --cpu --test-seti test-seti --cikti /tmp/cpu'
```

Beklenen: `drone_F1_klip = 0.9345`, 410 örnek, `tidl_aktif` 1.

## Modeli baştan üretmek

Veri hazırlığı, eğitim, eşik seçimi ve derleme komutları [eğitim kaydında](../training/README.md). v6 için [o koşunun oturum listesini](../training/oturumlar_v6.csv) kullanın (`OTURUM_DOSYASI`). Freesound klipleri `training/freesound_id_indir.py` ve `training/freesound_v6_yerlestir.py` ile alınır. v3a'nın listesi [`oturumlar_v3a.csv`](../training/oturumlar_v3a.csv). Ham veriler Git dışında tutulur. GPU ve eğitimdeki rastgelelik nedeniyle yeniden eğitim aynı ağırlıkları vermeyebilir.
