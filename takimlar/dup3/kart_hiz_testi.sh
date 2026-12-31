#!/usr/bin/env bash
# Kartta v8 hız yöntemlerini karşılaştırır (kademeli karar, INT8 YAMNet, canlı mod önbelleği).
#   bash kart_hiz_testi.sh          (yaklaşık 6-8 dk; sonuç ekranına yazılır ve ~/hiz_sonuc.txt'ye kaydedilir)
cd "$(dirname "$0")"
(
echo "== 1) Klip başına değerlendirme (141 klip). Sütunlar: kademe, model, AUC, fps, ort gecikme ms, p95 ms"
for cfg in "0 model" "1 model" "0 model_int8" "1 model_int8"; do
  set -- $cfg
  SES_KADEME=$1 python3 src/degerlendir.py --test-seti test-seti --sonuc /tmp/hiz_$1_$2.json --model $2 >/dev/null 2>&1
  python3 - "$1" "$2" <<PY
import json,sys
r=json.load(open("/tmp/hiz_%s_%s.json"%(sys.argv[1],sys.argv[2])))
print("kademe=%s  %-10s AUC=%s  fps=%s  ort=%s ms  p95=%s ms"%(sys.argv[1],sys.argv[2],r["metrik_degeri"],r.get("fps"),r.get("gecikme_ort_ms"),r.get("gecikme_p95_ms")))
PY
done
echo
echo "== 2) Canlı mod (sahte mikrofon: 20 sn normal + 10 sn arıza; 5 sn pencere, 1 sn adım)"
mkdir -p /tmp/fk
D="$PWD/test-seti/ses"
cat > /tmp/fk/arecord <<EOT
#!/bin/bash
for f in "$D"/normal/Normal_nf_22.wav "$D"/normal/Normal_nf_22.wav "$D"/abnormal/Ariza_b1f_00.wav; do tail -c +45 "\$f"; done
EOT
chmod +x /tmp/fk/arecord
for cfg in "0 model" "1 model" "1 model_int8"; do
  set -- $cfg
  PATH=/tmp/fk:$PATH SES_KADEME=$1 python3 src/infer.py --canli --pencere 5 --adim 1 --model $2 >/tmp/canli.txt 2>&1
  n=$(grep -c "ms)" /tmp/canli.txt); al=$(grep -c ANOMALI /tmp/canli.txt)
  ort=$(sed -n 's/.*(\([0-9.]*\) ms).*/\1/p' /tmp/canli.txt | awk '{t+=$1;n++} END{if(n)printf "%.1f",t/n}')
  echo "kademe=$1 $(printf '%-10s' $2) pencere=$n  ort süre=$ort ms  alarm=$al  | $(grep özet /tmp/canli.txt)"
done
) 2>&1 | tee ~/hiz_sonuc.txt
