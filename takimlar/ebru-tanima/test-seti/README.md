# test-seti/

Sınıflandırma biçiminde 78 ebru görseli ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)):

```
test-seti/
├── siniflar.txt          modelin sınıf sırası (0: battal ... 4: tarak)
├── kaynaklar.csv         her görselin özgün adı, kaynağı, yazarı/eseri, lisansı ve adresi
└── goruntuler/<sinif>/   battal 24 · bulbul_yuvasi 14 · cicekli 4 · sal 6 · tarak 30
```

- Görseller, eğitim betiğinin (`training/egit.py`) gruba duyarlı bölmesinde **test** parçasına düşenlerdir.
  Aynı kitaptan ya da aynı görselin kırpımlarından gelen görseller aynı gruba konduğu için eğitim ve test
  setinde aynı kaynaktan görsel yoktur. Bu görseller eğitimde de doğrulamada da kullanılmadı.
- Ticari olmayan lisanslı Harvard Art Museums görselleri (1 adet) test setinden çıkarıldı.
- Görseller en uzun kenarı 512 piksel olacak şekilde küçültüldü ve `<sinif>_<sıra>.jpg` olarak yeniden adlandırıldı.
- Lisanslar: 77 görsel Wikimedia Commons'tan (Public domain / No restrictions / CC0: 72, CC BY-SA 4.0: 3,
  CC BY-SA 2.0: 1, CC BY 2.5: 1), 1 görsel The Met Open Access'ten (CC0). Her görselin yazarı ve lisans
  bağlantısı `kaynaklar.csv`'dedir; CC BY ve CC BY-SA görseller yazar belirtilerek ve aynı lisansla paylaşılmaktadır.
- Kişisel veri içermez.
