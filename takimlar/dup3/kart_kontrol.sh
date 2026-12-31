#!/usr/bin/env bash
# Karttaki ilk kontrol: ortam, onnxruntime, ses cihazı, gecikme. Çıktıyı kopyalayıp gönderin.
cd "$(dirname "$0")"
echo "== sistem =="; uname -a; python3 --version
echo "== paketler =="; python3 -c "import numpy,scipy;print('numpy',numpy.__version__,'scipy',scipy.__version__)" 2>&1
python3 - <<'PY' 2>&1
try:
    import onnxruntime as ort
    print("onnxruntime", ort.__version__, "saglayicilar:", ort.get_available_providers())
except Exception as e:
    print("onnxruntime YOK:", e)
PY
echo "== ses cihazi =="; ls /dev/snd 2>&1 | head; arecord -l 2>&1 | head
echo "== degerlendirme (gercek veriyle egitilmis model, test-seti/ses) =="
export TEST_SETI=test-seti TAKIM_DIZINI=. CIKTI_DIZINI=/tmp/sonuc_deneme
mkdir -p "$CIKTI_DIZINI"; bash degerlendir.sh && cat "$CIKTI_DIZINI/sonuc.json"
