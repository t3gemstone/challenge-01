#!/usr/bin/env bash
# T3 Gemstone Challenge degerlendirme betigi (internetsiz, root).
set -euo pipefail

if [ -f /opt/t3-edgeai-env ]; then
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env >/dev/null 2>&1 || true
fi

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py \
    --test-seti "${TEST_SETI:-test-seti}" \
    --model model \
    --cikti "${CIKTI_DIZINI:-cikti}"
