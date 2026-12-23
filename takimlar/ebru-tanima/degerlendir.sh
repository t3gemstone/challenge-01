#!/usr/bin/env bash
# Değerlendirme betiği: modeli test-seti/ ile çalıştırıp $CIKTI_DIZINI/sonuc.json yazar.
# model/tidl/ içinde derlenmiş TIDL dosyaları varsa model hızlandırıcıda (C7x/MMA),
# yoksa ARM CPU'da çalışır. Hangisinin kullanıldığı sonuc.json'da "tidl_kullanildi" alanında yazar.
set -euo pipefail
python3 src/degerlendir.py --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json"
