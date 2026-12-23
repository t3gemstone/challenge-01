#!/usr/bin/env bash
# O1 üzerinde tek kayıtlık prova. Enter ile yeniden oynatılır.
set -eo pipefail
cd "$(dirname "$0")/.."
wav=${1:-"$HOME/demo/demo_itu_70s.wav"}
if [[ ! -r "$wav" ]]; then
    echo "WAV bulunamadı. Tam dosya yolunu verin." >&2
    exit 1
fi
mkdir -p kart_sonuclari
trap 'printf "\033[0m\033[?25h\n"; exit 130' INT
while true; do
    run=$(mktemp -d kart_sonuclari/panel-XXXXXXXX)
    printf '\033[2J\033[H  KnowlEdge   /   Model yükleniyor…'
    sudo bash -c '
        source /opt/t3-edgeai-env > "$1/sdk.log" 2>&1 || { echo "SDK yüklenemedi. $1/sdk.log" >&2; exit 1; }
        exec python3 -B src/dinle.py --arayuz --wav "$2" --kayit "$1/akis.csv" --rapor "$1/ozet.json"
    ' _ "$run" "$wav"
    python3 -B src/rapor.py "$run/akis.csv" "$run/ozet.json" "$run/rapor.html"
    [[ -t 0 ]] || break
    printf '\033[1;36m  Enter\033[0m  Tekrar oynat    \033[1;36mq\033[0m  Çıkış    '
    read -r yanit || break
    [[ -z "$yanit" ]] || break
done
