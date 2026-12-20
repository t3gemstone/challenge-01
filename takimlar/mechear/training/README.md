# training/

PC'de çalışan eğitim, değerlendirme, ONNX dönüştürme ve test seti betikleri. Kütüphane kodu `../src/mechear/`'dadır; betikler onu kendileri bulur. Veri setleri repoda yoktur; yolları `configs/dataset.yaml`'dadır. Paketler: `requirements-training.txt`.

```bash
# takım klasöründen çalıştırın
python training/prepare_dataset.py --config training/configs/dataset.yaml   # manifest + sabit gürültü karışımları
python training/build_cache.py --dataset-config training/configs/dataset.yaml
python training/train.py --config training/configs/train.yaml --name v2_online
python training/evaluate.py --checkpoint runs/v2_online/best.pt --split test
python training/export_onnx.py --checkpoint runs/v2_online/best.pt           # model.onnx + model_meta.json
python training/build_test_set.py --processed <MechEar>/dataset/processed/v1/test/raw \
    --us8k <UrbanSound8K> --per-class 18                                     # test-seti/ (yalnızca test bölümleri)
```

`v2_online_pc/`: teslim edilen modelin PC'deki tam test sonuçları (10 659 örnek, gürültü türü ve SNR'ye göre) ve eğitim ayarları.
