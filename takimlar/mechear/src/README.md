# src/

Kart üzerinde çalışan kod. Komutları bu klasörden çalıştırın.

| Yol | İçerik |
|---|---|
| `degerlendir.py` | `test-seti/` değerlendirmesi: her kaydı sınıflandırır, `sonuc.json` yazar (`../degerlendir.sh` çağırır) |
| `mechear/engine.py` | ONNX Runtime sınıflandırıcı (CPU; TIDL hazır ama derlenmiş model henüz yok) |
| `mechear/features.py` | NumPy log-mel öznitelikleri (eğitimle birebir aynı) |
| `mechear/sources.py` | mikrofon (`arecord` arka ucu), dosya ve simülasyon kaynakları |
| `mechear/doa.py` | SRP-PHAT yön bulma: mikrofon dizisi için, bu sürümde kullanılmıyor |
| `app/` | PySide6 canlı uygulama (`app/main.py`) |
| `configs/live_1mic.yaml` | tek USB mikrofon (`plughw:CARD=UC02,DEV=0`) ile canlı çalışma ayarları |
| `scripts/board_check.py` | ekransız kart denetimi: gecikme, ses aygıtları, kanal seviyeleri |
| `requirements-app.txt` | canlı uygulamanın ek Python paketleri |

```bash
sudo python3 app/main.py --config configs/live_1mic.yaml --source mic --autostart
```
