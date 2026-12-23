#!/usr/bin/env bash
# Kayip tahmin modelini test-seti/ ile calistirip $CIKTI_DIZINI/sonuc.json yazar.
# Internet gerekmez; yalnizca Python 3 + numpy (referans ortamda hazir).
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
CIKTI_DIZINI=${CIKTI_DIZINI:-./cikti}
TEST_SETI=${TEST_SETI:-./test-seti}
mkdir -p "$CIKTI_DIZINI"
python3 src/degerlendir.py --test-seti "$TEST_SETI" --model model/model.json --sonuc "$CIKTI_DIZINI/sonuc.json"
