#!/usr/bin/env bash
# MechEar değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz ve
# root olarak, /opt/t3-edgeai-env yüklüyken çalıştırır (ayrıntılar: olcum/README.md).
#
# test-seti/goruntuler/<sinif>/*.wav dosyalarının her birini MechEar modeliyle sınıflandırır ve
# $CIKTI_DIZINI/sonuc.json'ı yazar (ana metrik: macro-F1). Ayrıca tahminler.csv ve
# karisiklik_matrisi.csv dosyalarını da $CIKTI_DIZINI'ne yazar.
#
# Yalnızca numpy ve onnxruntime gerekir; ikisi de referans ortamda hazırdır.
# Model şu an CPU'da (ONNX Runtime CPUExecutionProvider) çalışır; TIDL derlemesi planlanan iştir.
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py \
    --test-seti "${TEST_SETI:-test-seti}" \
    --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json" \
    --provider cpu
