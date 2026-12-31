#!/usr/bin/env bash
# C7x (TIDL) ile YAMNet gövdesini 141 klipte dener. ÖNCE: sudo apt install t3-gem-o1-edgeai t3-edgeai-firmware && sudo reboot
#   bash kart_tidl_testi.sh      (kendi içinde sudo kullanır; ~3 dk)
cd "$(dirname "$0")"; D="$PWD"
for cfg in "0 model" "1 model" "1 model_int8"; do
  set -- $cfg
  sudo bash -c "source /opt/t3-edgeai-env >/dev/null 2>&1; cd $D; SES_TIDL=$1 PYTHONNOUSERSITE=1 python3 src/degerlendir.py --test-seti test-seti --sonuc /tmp/tidl_$1_$2.json --model $2 >/tmp/tidl_$1_$2.log 2>&1"
  python3 - "$1" "$2" <<PY
import json,sys
r=json.load(open("/tmp/tidl_%s_%s.json"%(sys.argv[1],sys.argv[2])))
print("TIDL=%s %-10s AUC=%s F1=%s fps=%s ort=%s ms p95=%s ms"%(sys.argv[1],sys.argv[2],r["metrik_degeri"],r.get("f1"),r.get("fps"),r.get("gecikme_ort_ms"),r.get("gecikme_p95_ms")))
PY
done
