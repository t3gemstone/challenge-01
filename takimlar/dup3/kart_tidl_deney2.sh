#!/usr/bin/env bash
# TIDL açık: gürültü modeli + canlı mod (sahte mikrofon) süreleri. ~3 dk.   bash kart_tidl_deney2.sh
cd "$(dirname "$0")"; D="$PWD"
PP=/usr/local/lib/python3.10/dist-packages:$HOME/.local/lib/python3.10/site-packages
sudo bash -c "source /opt/t3-edgeai-env >/dev/null 2>&1; cd $D; SES_TIDL=1 PYTHONPATH=$PP python3 src/degerlendir.py --test-seti test-seti --sonuc /tmp/t2_g.json --model model_gurultu >/tmp/t2_g.log 2>&1"
python3 -c "import json;r=json.load(open('/tmp/t2_g.json'));print('TIDL=1 model_gurultu AUC=%s ort=%s ms p95=%s ms'%(r['metrik_degeri'],r.get('gecikme_ort_ms'),r.get('gecikme_p95_ms')))"
mkdir -p /tmp/fk; T="$D/test-seti/ses"
printf '#!/bin/bash\nfor f in %s/normal/Normal_nf_22.wav %s/normal/Normal_nf_22.wav %s/abnormal/Ariza_b1f_00.wav; do tail -c +45 "$f"; done\n' "$T" "$T" "$T" > /tmp/fk/arecord; chmod +x /tmp/fk/arecord
for t in 0 1; do
  sudo bash -c "source /opt/t3-edgeai-env >/dev/null 2>&1; cd $D; PATH=/tmp/fk:\$PATH SES_TIDL=$t PYTHONPATH=$PP python3 src/infer.py --canli --pencere 5 --adim 1 --model model_int8 >/tmp/t2_c$t.txt 2>&1"
  ort=$(sed -n 's/.*(\([0-9.]*\) ms).*/\1/p' /tmp/t2_c$t.txt | awk '{s+=$1;n++} END{if(n)printf "%.1f",s/n}')
  echo "canli TIDL=$t model_int8 ort pencere suresi=$ort ms alarm=$(grep -c ANOMALI /tmp/t2_c$t.txt) | $(grep özet /tmp/t2_c$t.txt)"
done
