# test-seti/

195 adet 4 sn, 16 kHz, mono, 16 bit WAV; 11 sınıf. Biçim: `siniflar.txt` + `goruntuler/<sinif>/*.wav` (sınıflandırma biçimi, görüntü yerine ses). `kaynaklar.csv` her kaydın kaynağını verir.

Yalnızca eğitimde ve doğrulamada kullanılmamış test bölümlerinden: UrbanSound8K fold 10, ESC-50 fold 5, FLEURS test. Oluşturan betik: `../training/build_test_set.py`.
