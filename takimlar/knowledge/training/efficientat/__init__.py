"""EfficientAT MobileNetV3 ses modelleri (MIT lisansı, bkz. LICENSE).

Kaynak: https://github.com/fschmid56/EfficientAT (models/mn/), commit KAYNAK_COMMIT dosyasında.
Değişiklikler: import yolları paket içine göre düzeltildi, helpers.utils bağımlılığı ve get_model
içindeki print kaldırıldı. Ön eğitimli ağırlıklar GitHub Releases'ten ayrıca indirilir
(training/agirlik_indir.sh).
"""
from .model import get_model  # noqa: F401
