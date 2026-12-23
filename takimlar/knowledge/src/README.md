# O1 üzerinde çalışma ve ölçüm

Komutlar fiziksel kartta, Ubuntu terminalinde, **repo kökünden** çalışır. İlk oturumda test seti gerekmez. [Sürüm kaydı](../docs/surum.md) ve [saha ölçümü](../docs/saha.md).

## 1. Donanımı tanı

```bash
cat /etc/os-release
uname -m
dpkg-query -W t3-gem-o1-edgeai
ls -l /opt/t3-edgeai-env
command -v arecord && arecord -l
sudo bash -c 'source /opt/t3-edgeai-env && python3 -c "import numpy, onnxruntime as o; print(numpy.__version__, o.__version__, o.get_available_providers())"'
```

Depodaki referans ortam Gemstone OS Minimal v2026.1, Ubuntu 22.04 ve Edge AI 11.0. Dosya veya paket eksikse [kart rehberi](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/getting-started) ile kurulu sürümü karşılaştırın. Uzak kart hakkındaki eski notlar bu cihazın durumunu göstermez.

## 2. Test setini açmadan ölç

```bash
sudo bash takimlar/knowledge/src/kart_testi.sh --on-kontrol
```

`hiz_olcum.py` sentetik giriş kullanır. Çıktıda yalnız CPU satırı varsa hızlandırma iddiasında bulunmayın. TIDL sağlayıcısının listelenmesi tek başına gerçek donanım kullanımının kanıtı sayılmaz. Çalışma günlüğünü ve varsa kartın hızlandırıcı kullanım ölçümünü saklayın. Model zamanı ile log-mel dahil toplam süreyi ayrı yazın.

## 3. Mikrofon ve ekran

```bash
sudo bash -c 'source /opt/t3-edgeai-env && cd takimlar/knowledge && python3 src/dinle.py --arayuz --kayit /tmp/knowledge-canli.csv'
```

- `dinle.py` önce `sounddevice` kullanmayı dener. Bu yolda `--cihaz` için sayısal cihaz numarası kullanılır. Diğer yol ALSA `arecord` aracıdır. Örneğin `arecord -l` kart 1, cihaz 0 gösteriyorsa `--cihaz plughw:1,0` eklenebilir.
- `arecord`, `alsa-utils` içindedir. Her iki giriş aracı da yoksa canlı deneme yapılamaz. WAV değerlendirmesi mikrofondan bağımsızdır.
- Ekran sorununda `--arayuz` seçeneğini kaldırarak terminali kontrol edin. `--kayit` tahminleri CSV'ye yazar. Çıkış Ctrl+C. Demo için varsayılan karar ayarlarını koruyun. `--ortam-ogren` kullanılırsa jüri denemesinden farklı olduğunu açıklayın.

**Mikrofonsuz prova sesi.** Kartta `~/demo/demo_itu_70s.wav` hazır (repoda yok). Test paketinden değil, ITU ARIS kalibrasyon kayıtlarından (CC BY 4.0) birleştirildi: 0–20 s ortam, 20–50 s drone, 50–70 s ortam. Kesitlerin listesi yanındaki JSON dosyasında. v3 (`0d5114e`, 2 s ortalama, eşik 0,85) ile alarm 22,0. saniyede başladı ve tam 50,0. saniyede bitti; tek alarm, ortam bölümlerinde yanlış alarm yok. v2 (1 s, 0,95) aynı sonucu vermişti. Önceki aday (`96f12a3`, 5 s ortalama) aynı seste 24,5–50,5 s arası alarm vermişti.

```bash
sudo bash -c 'source /opt/t3-edgeai-env && cd takimlar/knowledge && python3 src/dinle.py --arayuz --wav ~gemstone/demo/demo_itu_70s.wav'
```

Hoparlörden çalıp mikrofonla dinletirken bunun bir kayıt olduğunu videoda söyleyin.

## 4. Paket hazır ve model sabitken

```bash
python3 takimlar/knowledge/training/paket_kontrol.py
sudo bash takimlar/knowledge/src/kart_testi.sh
sudo python3 olcum/calistir.py --takim knowledge
```

`kart_testi.sh` test kliplerini okur. `kart_sonuclari/<tarih-saat>/` altında günlük, hız ve sınıf denemelerini inceleyin. Betik hata halinde durur. `varsayilan/` ve `cpu/` sonuçlarını test listesiyle karşılaştırır. Ön kontrol mikrofon akışını denemez. Her iki sonuç dosyasını ve günlükteki gerçek arka ucu kontrol edin.

`ozellik.py` sesi işler, `cikarim.py` modeli yükler, `arayuz.py` terminal görünümünü çizer. `degerlendir.py` klipler için `sonuc.json` ve `tahminler.json` üretir. Nihai ölçümde yarışma betiğinin [çıktılarını](../../../olcum/README.md) kullanın.
