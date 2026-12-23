# AnkaraEdgeAI - Endüstriyel Motorlarda Uçta Yapay Zekâ Destekli Anomali ve Arıza Tahmin Sistemi

## Proje Özeti
Bu proje, üretim hatları ve pompa sistemlerinde kullanılan endüstriyel motorların sıcaklık ve titreşim verilerini doğrudan uç cihaz (Edge AI) üzerinde gerçek zamanlı işleyerek olası mekanik ve elektriksel arızaları önceden tespit etmek amacıyla geliştirilmiştir.

## Problem ve Çözüm
* **Problem:** Bulut tabanlı izleme sistemlerinde oluşan gecikmeler, internet kesintileri ve veri güvenliği riskleri kritik motor arızalarına geç müdahale edilmesine yol açmaktadır.
* **Çözüm:** Sensör verileri yerel uç birimde işlenerek milisaniyeler içinde anomali tespiti yapılır; plansız duruşlar ve yüksek bakım maliyetleri önlenir.

## Dosya Yapısı
* `src/main.py`: Sıcaklık ve titreşim verilerini analiz eden anomali tespit algoritması (Ana kod dosyası).
* `test-seti/sensor_verileri.csv`: Modelin doğrulanması için kullanılan örnek motor sensör veri seti.
* `degerlendir.sh`: Test seti üzerinde algoritmayı otomatik çalıştıran değerlendirme betiği.

## Çalıştırma
```bash
bash takimlar/AnkaraEdgeAI/degerlendir.sh
```
https://youtu.be/LT3xgot2F7s
