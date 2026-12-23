#!/usr/bin/env bash
# Eğitim veri setlerini orijinal kaynaklarından indirir.
# Veri setleri repoya konmaz (boyut + lisans: bazıları yeniden dağıtılamaz); bu betik herkesin
# aynı veriyi aynı kaynaktan almasını sağlar.
#
# Kullanım:
#   bash training/veri_indir.sh                 # hepsi (~8 GB)
#   bash training/veri_indir.sh esc50 musan     # yalnızca seçilenler
#   VERI_DIZINI=/baska/yer bash training/veri_indir.sh
#
# Varsayılan hedef: reponun yanındaki data/ klasörü (repo/../data). Betik tekrar çalıştırılabilir;
# inmiş olanları atlar.
#
# Gereken: curl, unzip ve huggingface_hub (pip install huggingface_hub) -> `hf` komutu.
set -euo pipefail

BETIK_DIZINI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_KOKU="$(cd "$BETIK_DIZINI/../../.." && pwd)"
VERI_DIZINI="${VERI_DIZINI:-$(dirname "$REPO_KOKU")/data}"
mkdir -p "$VERI_DIZINI"
echo "Hedef klasör: $VERI_DIZINI"

HF="$(command -v hf || true)"
hf_indir() {  # $1 = HF dataset adı, $2 = hedef klasör, $3.. = ek argümanlar
    if [[ -z "$HF" ]]; then
        echo "HATA: 'hf' komutu yok. Kurun: pip install huggingface_hub" >&2
        exit 1
    fi
    "$HF" download "$1" --repo-type dataset --local-dir "$2" "${@:3}"
}

# DADS: Drone Audio Detection Samples (MIT). 180k klip, 16 kHz mono, etiket 0=drone yok, 1=drone.
# https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples
dads() {
    local d="$VERI_DIZINI/dads"
    if [[ "$(ls "$d/data" 2>/dev/null | wc -l)" -ge 39 ]]; then echo "[dads] zaten var"; return; fi
    echo "[dads] indiriliyor (~6.8 GB)..."
    hf_indir geronimobasso/drone-audio-detection-samples "$d"
}

# ESC-50 (CC BY-NC 3.0). 2000 klip, 50 çevresel ses sınıfı, 44.1 kHz, 5 sn.
# https://github.com/karolpiczak/ESC-50
esc50() {
    local d="$VERI_DIZINI/esc50"
    if [[ -f "$d/meta/esc50.csv" ]]; then echo "[esc50] zaten var"; return; fi
    echo "[esc50] indiriliyor (~600 MB)..."
    local gecici; gecici="$(mktemp -d)"
    curl -L --fail -o "$gecici/esc50.zip" https://github.com/karolpiczak/ESC-50/archive/master.zip
    unzip -q "$gecici/esc50.zip" -d "$gecici"
    rm -rf "$d"; mv "$gecici/ESC-50-master" "$d"; rm -rf "$gecici"
}

# MUSAN, yalnızca noise/ alt kümesi (CC BY 4.0). 929 gürültü kaydı, ~6 saat, 16 kHz.
# https://www.openslr.org/17 (HuggingFace yansısı: FluidInference/musan)
musan() {
    local d="$VERI_DIZINI/musan"
    if [[ -d "$d/noise" ]] && [[ "$(find "$d/noise" -name '*.wav' | wc -l)" -ge 770 ]]; then  # HF yansısında 774 wav var (orijinal 929)
        echo "[musan] zaten var"; return
    fi
    echo "[musan] noise/ indiriliyor (~0.6 GB)..."
    hf_indir FluidInference/musan "$d" --include "noise/*"
}

# RWTH Aachen Wind Noise Database (MIT). Gerçek dış mekân mikrofon rüzgârı, 16 kHz.
# https://www.iks.rwth-aachen.de/forschung/tools-downloads/databases/wind-noise-database/
ruzgar() {
    local d="$VERI_DIZINI/ruzgar_rwth"
    if [[ -n "$(find "$d" -name '*.wav' 2>/dev/null | head -1)" ]]; then echo "[ruzgar] zaten var"; return; fi
    echo "[ruzgar] indiriliyor (~18 MB)..."
    local gecici; gecici="$(mktemp -d)"
    curl -L --fail -o "$gecici/wind.zip" \
        https://www.iks.rwth-aachen.de/fileadmin/user_upload/downloads/forschung/tools-downloads/wind_noise_database.zip
    mkdir -p "$d"; unzip -q "$gecici/wind.zip" -d "$d"; rm -rf "$gecici"
}

HEPSI=(dads esc50 musan ruzgar)
SECILEN=("$@")
[[ ${#SECILEN[@]} -eq 0 ]] && SECILEN=("${HEPSI[@]}")
for ad in "${SECILEN[@]}"; do
    case "$ad" in
        dads|esc50|musan|ruzgar) "$ad" ;;
        *) echo "Bilinmeyen veri seti: $ad (seçenekler: ${HEPSI[*]})" >&2; exit 1 ;;
    esac
done
echo "Bitti. Boyutlar:"
du -sh "$VERI_DIZINI"/* 2>/dev/null || true
