#!/usr/bin/env bash
# sudo bash src/wav_prova.sh SES.wav YENI_DIZIN [tekrar]
set -eo pipefail
if [[ $# -lt 2 || $# -gt 3 || ! -f "$1" || ! ${3:-1} =~ ^[1-9][0-9]*$ ]]; then
    echo "Kullanım: $0 SES.wav YENI_DIZIN [tekrar]" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
source /opt/t3-edgeai-env
mkdir -- "$2"
trap 'echo "HATA $i" >> "$2/durum"' ERR
for ((i=1; i<=${3:-1}; i++)); do
    echo "BAŞLADI $i $SECONDS" >> "$2/durum"
    cat /sys/class/thermal/thermal_zone*/temp >> "$2/sicaklik"
    python3 "$src/dinle.py" --wav "$1" --kayit "$2/$i.csv" > "$2/$i.log" 2>&1
    grep -q "TIDL (C7x/MMA)" "$2/$i.log"
    python3 - "$1" "$2/$i.csv" >> "$2/durum" <<'PY'
import csv, math, statistics, sys, wave
with wave.open(sys.argv[1], 'rb') as w:
    beklenen = w.getnframes() * 2 // w.getframerate()
with open(sys.argv[2], encoding='utf-8') as f:
    ms = [float(r['gecikme_ms']) for r in csv.DictReader(f)]
if not ms or len(ms) != beklenen or not all(math.isfinite(x) and 0 <= x < 500 for x in ms):
    sys.exit("Pencere sayısı veya gecikme kontrolü başarısız")
print("OK", len(ms), round(statistics.mean(ms), 3), max(ms))
PY
done
echo "BİTTİ $SECONDS" >> "$2/durum"
