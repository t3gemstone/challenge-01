#!/usr/bin/env bash
# Demo düzeneğinde (gerçek motor + mikrofon) NORMAL sesle modeli kalibre eder.
#   bash kalibrasyon.sh                      # mikrofondan 18 klip x 10 sn = 3 dk normal ses kaydeder
#   bash kalibrasyon.sh --klip 36 --sure 5 --cihaz plughw:1,0   # 5 sn'lik klipler: canlıda --pencere 5 kullan (daha hızlı alarm)
#   bash kalibrasyon.sh --klasor kayitlarim  # hazır .wav'lardan (16 kHz mono önerilir)
# Sonuç: model_kal/  ->  python3 src/infer.py --canli --model model_kal
set -euo pipefail
cd "$(dirname "$0")"
KLIP=18; SURE=10; CIHAZ=default; KLASOR=""; CIKTI=model_kal
while [ $# -gt 0 ]; do
  case "$1" in
    --klip) KLIP="$2"; shift 2;;
    --sure) SURE="$2"; shift 2;;
    --cihaz) CIHAZ="$2"; shift 2;;
    --klasor) KLASOR="$2"; shift 2;;
    --cikti) CIKTI="$2"; shift 2;;
    *) echo "bilinmeyen: $1"; exit 1;;
  esac
done
if [ -z "$KLASOR" ]; then
  KLASOR=kalibrasyon/normal; rm -rf kalibrasyon; mkdir -p "$KLASOR"
  echo ">> Motor NORMAL çalışırken $KLIP x $SURE sn kayıt alınacak (toplam $((KLIP*SURE)) sn)."
  for i in $(seq 1 "$KLIP"); do
    arecord -D "$CIHAZ" -f S16_LE -r 16000 -c 1 -d "$SURE" -q "$KLASOR/n_$(printf %02d "$i").wav"
    echo "   kayıt $i/$KLIP tamam"
  done
fi
echo ">> Eğitim başlıyor"
time python3 training/egit_birlesik.py --normal-klasor "$KLASOR" --yamnet-onnx model/emb/yamnet.onnx --cikti "$CIKTI"
echo ">> Bitti. Canlı izleme: python3 src/infer.py --canli --cihaz $CIHAZ --pencere $SURE --model $CIKTI"
