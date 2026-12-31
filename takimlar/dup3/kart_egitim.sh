#!/usr/bin/env bash
# Kartta EGITIM + jüri testi. Önce egitim_verisi.zip kartın ana dizininde (~/) olmalı, bu betik ses-anomali/ içinde çalışır.
#   bash kart_egitim.sh        (sudo kullanır; yaklaşık 10-20 dk)
cd "$(dirname "$0")"; D="$PWD"
[ -d egitim_temel ] || unzip -o -q ../egitim_verisi.zip -d .
for set in temel genis; do
  echo "=== egitim_$set kartta egitiliyor ==="
  SECONDS=0
  sudo bash -c "source /opt/t3-edgeai-env >/dev/null 2>&1; cd $D; PYTHONNOUSERSITE=1 python3 training/egit_birlesik.py --normal-klasor egitim_$set --yamnet-onnx model/emb/yamnet.onnx --cikti model_kart_$set --batch-onnx 32 > /tmp/egit_$set.log 2>&1; tail -4 /tmp/egit_$set.log"
  echo "egitim suresi: $SECONDS sn"
  sudo bash -c "source /opt/t3-edgeai-env >/dev/null 2>&1; cd $D; SES_TIDL=1 PYTHONNOUSERSITE=1 python3 src/degerlendir.py --test-seti test-seti --sonuc /tmp/kart_$set.json --model model_kart_$set >/tmp/kart_$set.log 2>&1"
  python3 - "$set" <<PY
import json,sys
r=json.load(open("/tmp/kart_%s.json"%sys.argv[1]))
print("KART-EGITIMLI %-6s AUC=%s fps=%s ort=%s ms F1=%s"%(sys.argv[1],r["metrik_degeri"],r.get("fps"),r.get("gecikme_ort_ms"),r.get("ek_metrikler",{}).get("F1")))
PY
done
