#!/usr/bin/env bash
# olcum/calistir.py tarafından takım klasöründe çalıştırılır (internet yok).
set -euo pipefail
cd "${TAKIM_DIZINI:-.}"
python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --sonuc "${CIKTI_DIZINI:-.}/sonuc.json"
