# training/

Eğitim kartta değil, dizüstü bilgisayarda yapıldı (Python 3, numpy, scikit-learn; ONNX için skl2onnx).

```bash
# yer istasyonunun ~/baglanti_kayit/ klasöründeki kayit_*.csv dosyaları
python3 training/test_seti_hazirla.py <kayit_klasoru>   # test_kayitlari.txt'deki kayıtlardan test-seti/
python3 training/egit.py <kayit_klasoru>                # kalan kayıtlarla eğitim → model/model.json
```

Eğitim verisi bu klasörde yoktur; niteliği ana README'nin "Model" başlığında anlatılmıştır.

Süper çözünürlük modeli:
- `sr/quicksr_egitim.ipynb`: QuickSR x2 eğitimi (Kaggle, T4 GPU, DIV2K).
- `sr/quicksr_tidl_derle.ipynb`: 480x360 girişli ONNX'in TI edgeai-tidl-tools 11_00_06_00 ile C7x/MMA için INT8 derlenmesi (Google Colab ya da Kaggle; x86 + internet gerekir).
- `sr_test_seti_hazirla.py <kare_klasoru>`: kamera karelerinden `test-seti/sr/` üretir.
