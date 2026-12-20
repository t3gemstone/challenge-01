# model/

- `model.json`: eğitilmiş kayıp tahmin modeli (ölçekleme + lojistik regresyon ağırlıkları, karar eşiği). `src/kayip_model.py` ile yüklenir; ek paket gerektirmez.
- `model.onnx`: aynı modelin ONNX hâli (`training/egit.py` üretir).
- `sr/quicksr_x2_360x480.onnx`: süper çözünürlük modeli (x2, giriş 1x3x360x480).
- `sr/artifacts/`: aynı modelin C7x/MMA için TIDL 11.00 ile derlenmiş INT8 dosyaları (`training/sr/quicksr_tidl_derle.ipynb`).
