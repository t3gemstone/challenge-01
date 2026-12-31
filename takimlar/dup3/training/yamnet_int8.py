"""YAMNet ONNX -> INT8 (yalnızca Conv katmanları, statik QDQ). Ön işleme (log-mel) float kalır.
  python3 training/yamnet_int8.py --onnx model/emb/yamnet.onnx --klasor veri/egitim/normal --cikti yamnet_int8.onnx
Not: sonuç modelin embedding'leri değişir; birleşik modeli bu onnx ile yeniden eğitin (egit_birlesik.py --yamnet-onnx ...)."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ozellik import ses_yukle  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--klasor", required=True, help="kalibrasyon için normal kayıtlar")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--adet", type=int, default=24)
    a = ap.parse_args()
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    dosyalar = sorted(p for p in Path(a.klasor).rglob("*.wav"))[: a.adet]
    ses = [ses_yukle(p).astype(np.float32) for p in dosyalar]

    class Okuyucu(CalibrationDataReader):
        def __init__(self):
            self.it = iter(ses)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"waveform": x}

    quantize_static(a.onnx, a.cikti, Okuyucu(), quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=["Conv"], per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    print("yazildi:", a.cikti, round(Path(a.cikti).stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
