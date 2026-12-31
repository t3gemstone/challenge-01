#!/usr/bin/env bash
# Demo provası: kompresör klipleriyle kalibrasyon -> canlı mod (60 sn normal + 60 sn arıza), marj 1.3 ve 1.5. ~5 dk.
#   (önce ~/kompresor_klip.zip karta yüklenmiş olmalı)   bash kart_demo_provasi.sh
cd "$(dirname "$0")"; D="$PWD"; P=/tmp/prova; sudo rm -rf $P; mkdir -p $P/fk && cd $P && unzip -o -q ~/kompresor_klip.zip && cd $D
mkdir -p $P/kal $P/test_n $P/test_a
for f in $P/kompresor_klip/normal/*.wav; do b=$(basename $f .wav); i=${b##*__}; if [ $((10#$i)) -lt 30 ]; then cp $f $P/kal/; else cp $f $P/test_n/; fi; done
echo "== kalibrasyon (60 normal klip)"; sudo bash kalibrasyon.sh --klasor $P/kal --cikti $P/model_p 2>&1 | grep "embedding yontemi"; ls $P/model_p/emb; cat $P/model_p/emb/emb.json; echo
# sahte mikrofon: 6 normal klip (60 sn) + 6 arıza klibi (60 sn, farklı durumlar)
N=$(ls $P/test_n/*.wav | awk 'NR%10==1' | head -6); A=$(for s in 00 02 05 09 12 18; do ls $P/kompresor_klip/anomaly/anomaly_id_${s}__05.wav; done)
printf '#!/bin/bash\nfor f in %s %s; do tail -c +45 "$f"; done\n' "$(echo $N)" "$(echo $A)" > $P/fk/arecord; chmod +x $P/fk/arecord
for m in 1.3 1.5; do
  sudo bash -c "cd $D; PATH=$P/fk:\$PATH python3 src/infer.py --canli --pencere 5 --adim 1 --model $P/model_p --marj $m > $P/canli_$m.txt 2>&1"
  python3 - $m $P <<'PY'
import sys,re
m,P=sys.argv[1],sys.argv[2]
L=[l for l in open(f"{P}/canli_{m}.txt",errors="ignore") if re.search(r"\(\s*[\d.]+ ms\)",l)]
al=[("ANOMALI" in l) for l in L]; n=len(al)
ilk=al[:56]; son=al[60:]
ilk_alarm=sum(ilk); son_alarm=sum(son)
ilk_ok=next((i for i,a in enumerate(al[56:],0) if a),None)
print(f"marj {m}: {n} pencere | NORMAL kisim ({len(ilk)} pencere) yanlis alarm: {ilk_alarm} | ARIZA kisim ({len(son)} pencere) alarm: {son_alarm} | ilk alarm, arizaya gecisten sonra {ilk_ok} pencere")
PY
done
