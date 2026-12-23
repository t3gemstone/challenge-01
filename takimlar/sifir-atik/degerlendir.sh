#!/usr/bin/env bash
# Juri degerlendirme betigi (olcum/calistir.py bu dosyayi internetsiz, root olarak calistirir).
# Tanimli ortam degiskenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
#
# Ne yapar: test-seti/goruntuler/<sinif>/*.jpg goruntulerini
#   omurga (RegNetX-200MF, TIDL hizlandiricisi) + softmax siniflandirici (CPU) ile siniflandirir,
#   macro-F1, dogruluk, FPS ve gecikmeyi $CIKTI_DIZINI/sonuc.json dosyasina yazar.
#   Ek olarak yalniz-CPU karsilastirmasi (hizlanma kati), tahminler.csv ve karisiklik_matrisi.csv uretir.
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
CIKTI="${CIKTI_DIZINI:-$(pwd)/cikti}"
mkdir -p "$CIKTI"
python3 src/degerlendir.py \
  --test-seti "${TEST_SETI:-test-seti}" \
  --cikti "$CIKTI" \
  --sonuc "$CIKTI/sonuc.json"
