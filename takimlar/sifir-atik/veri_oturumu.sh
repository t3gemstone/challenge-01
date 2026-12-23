#!/bin/bash
# Kullanim:  bash veri_oturumu.sh egitim   |   bash veri_oturumu.sh test
cd "$(dirname "$0")"
source /opt/t3-edgeai-env >/dev/null 2>&1
pkill -f "src/veri_topla.py|src/fotograf_isle.py|src/canli.py" 2>/dev/null; pkill -f gst-launch-1.0 2>/dev/null; sleep 1
MOD=${1:-egitim}
if [ "$MOD" = test ]; then EK="--test"; ADET=(35 35 35 35 35 30); else EK=""; ADET=(70 70 70 70 70 40); fi
SINIF=(plastik cam metal kagit organik bos)
for i in "${!SINIF[@]}"; do
  s=${SINIF[$i]}; n=${ADET[$i]}
  echo; echo "=== $s ($MOD): $n fotograf. Hazirsaniz Enter, bu sinifi atlamak icin a + Enter ==="
  read -r c; [ "$c" = a ] && continue
  python3 src/veri_topla.py $EK --sinif "$s" --adet "$n"
done
echo; echo "== Fotograf sayilari"
for d in veri/egitim/* test-seti/goruntuler/*; do [ -d "$d" ] && echo "$d: $(ls "$d" | wc -l)"; done
