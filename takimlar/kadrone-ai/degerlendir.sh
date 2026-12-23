#!/usr/bin/env bash
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
source src/o1_ortam.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --cikti "${CIKTI_DIZINI:-yerel-sonuc}"
