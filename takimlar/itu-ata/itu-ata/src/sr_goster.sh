#!/usr/bin/env bash
# Yer istasyonunda: canli goruntu, solda klasik buyutme, sagda yapay zeka (QuickSR x2, C7x).
# Once yer.py calisiyor olmali. goruntu.sh ile ayni anda calismaz (ayni portu kullanir).
cd "$(dirname "$0")/.."
export DISPLAY=${DISPLAY:-:0}
echo "baslatiliyor" > /tmp/gemstone_sr.txt
YAZI="drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:textfile=/tmp/gemstone_sr.txt:reload=1:expansion=none:x=10:y=10:fontsize=26:fontcolor=yellow:box=1:boxcolor=black@0.6"
sudo bash -c ". /opt/t3-edgeai-env >/dev/null 2>&1; exec python3 src/sr_izle.py $*" \
  | ffplay -loglevel warning -f rawvideo -pixel_format gbrp -video_size 1920x720 -framerate 30 -i - -vf "$YAZI"
