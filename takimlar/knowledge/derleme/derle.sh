#!/usr/bin/env bash
# Modeli TIDL ile derler: Docker imajını kurar (ilk seferde), kalibrasyon verisini ve modeli konteynere bağlar.
#
# Kullanım (takım klasöründen):
#   bash derleme/derle.sh [model/drone_mn10.onnx] [16|8]   (teslim: 16; 8 bit denemeleri: derleme/deneyler/)
# Önce: python derleme/kalibrasyon_hazirla.py   (VERI_DIZINI/tidl/kalibrasyon.npy)
# Ek TIDL seçenekleri: AYAR='{"accuracy_level": 9, ...}' bash derleme/derle.sh ...
# Çıktı: model/artifacts/   (kartta TIDLExecutionProvider'a verilecek klasör)
set -euo pipefail
cd "$(dirname "$0")/.."
KLASOR=$(pwd)
VERI_DIZINI=${VERI_DIZINI:-$(cd ../../.. && pwd)/data}
MODEL=${1:-model/drone_mn10.onnx}
BIT=${2:-16}
CIKTI=${CIKTI:-model/artifacts}
IMAJ=knowledge-tidl:11_00_06_00

docker image inspect "$IMAJ" >/dev/null 2>&1 || DOCKER_BUILDKIT=0 docker build --network host -t "$IMAJ" derleme/
calistir() {
    docker run --rm --network none --user "$(id -u):$(id -g)" --memory 8g \
        -v "$KLASOR":/is -v "$VERI_DIZINI/tidl":/kal:ro \
        "$IMAJ" python3 -u derleme/derle.py --model "$MODEL" --kalibrasyon /kal/kalibrasyon.npy \
        --cikti "$CIKTI" --bit "$BIT" --asama "$1" ${AYAR:+--ayar "$AYAR"}
}
mkdir -p "$(dirname "$CIKTI")"
calistir derle > "$CIKTI.log" 2>&1 || { tail -30 "$CIKTI.log"; exit 1; }
echo "Derleme bitti (günlük: $CIKTI.log)"
calistir dogrula 2>/dev/null | sed -n '/^== /,$p'
