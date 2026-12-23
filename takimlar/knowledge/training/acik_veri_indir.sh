#!/usr/bin/env bash
# Açık drone veri setlerini indirir (lisansları yeniden dağıtıma ve yarışmada kullanıma uygun olanlar).
# Ardından: python training/acik_veri_hazirla.py --itu ... --svan ... --kielce ...   (komutu en sonda yazar)
#
#   ITU ARIS Lab. Acoustic Drone Dataset  CC BY 4.0   169 MB   doi:10.5281/zenodo.22682339
#   Svanström drone detection dataset     CC0         311 MB   doi:10.5281/zenodo.5500576  (videolar silinir)
#   Kielce UAV dataset (17 drone)         CC BY 4.0   12 GB    doi:10.5281/zenodo.15190811
#        Her zip indirilir, yalnızca OLYMPUSLS11 ses kayıtları çıkarılır ('_sekwencja' = sesli komut, ALINMAZ),
#        zip silinir. Diskte kalan ~4,5 GB (44,1 kHz). --kielce-yok ile atlanır.
#   DDL Surrey saha kayıtları             CC BY 4.0   ~3,9 GB indirilir, diskte ~70 MB   doi:10.5281/zenodo.6459183
#        training/ddl_indir.py: 12,6 GB zip'ten HTTP Range ile oturum başına %35 (10 s bloklar), 16 kHz mono.
#   16 kanallı DJI Flip seti              CC BY 4.0   ~1,2 GB indirilir, diskte ~0,7 GB   doi:10.5281/zenodo.23613504
#        training/flip_indir.py: 19 GB zip'ten kayıt başına tek kanal (insan sesi içeren 'kalabalık' hariç).
#
# Kullanım: bash training/acik_veri_indir.sh [HEDEF]      (varsayılan: <repo>/../data/acik)
#           bash training/acik_veri_indir.sh "" --kielce-yok
set -euo pipefail
export MSYS_NO_PATHCONV=1
BURASI="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"  # Windows python C:/ yolu ister
HEDEF="${1:-$BURASI/../../../../data/acik}"
[ -z "$HEDEF" ] && HEDEF="$BURASI/../../../../data/acik"
KIELCE=1
[ "${2:-}" = "--kielce-yok" ] && KIELCE=0
mkdir -p "$HEDEF"
HEDEF="$(cd "$HEDEF" && (pwd -W 2>/dev/null || pwd))"
cd "$HEDEF"

indir() {  # url dosya md5
    if [ -f "$2" ] && [ "$(md5sum "$2" | cut -d' ' -f1)" = "$3" ]; then echo "  var: $2"; return; fi
    echo "  indiriliyor: $2"
    curl -sSL --retry 5 --retry-delay 5 -C - -o "$2" "$1" || curl -sSL --retry 5 -o "$2" "$1"
    [ "$(md5sum "$2" | cut -d' ' -f1)" = "$3" ] || { echo "MD5 TUTMADI: $2"; exit 1; }
}

echo "== ITU ARIS"
if [ ! -f itu/itu-aris-lab-acoustic-drone-dataset/groups.json ]; then
    mkdir -p itu && indir "https://zenodo.org/records/22682339/files/itu-aris-lab-acoustic-drone-dataset-v1.0.0.zip?download=1" \
        itu/itu.zip 64aed06e8dac417d0c3c7db0e3ac340b
    (cd itu && unzip -q -o itu.zip && rm itu.zip)
fi

echo "== Svanström"
if [ ! -f svan/audio/DRONE_001.wav ]; then
    mkdir -p svan && indir "https://zenodo.org/records/5500576/files/DroneDetectionThesis/Drone-detection-dataset-v1.0.0.zip?download=1" \
        svan/svan.zip 5d9b891a87857b3d9ee8872e8a1f0f0f
    (cd svan && unzip -q -o svan.zip "*/Data/Audio/*" "*/LICENSE" -d x && mkdir -p audio \
        && cp x/*/Data/Audio/*.wav audio/ && cp x/*/LICENSE audio/LICENSE_CC0.txt && rm -rf x svan.zip)
fi

if [ "$KIELCE" = 1 ]; then
    echo "== Kielce (17 zip, tek tek; kesilirse yeniden çalıştırın, bitenler atlanır)"
    mkdir -p kielce
    # ad md5 (zenodo kaydındaki)
    while read -r AD MD5; do
        [ -z "$AD" ] && continue
        if [ -f "kielce/$AD/.tamam" ]; then echo "  var: $AD"; continue; fi
        Z="kielce/$AD.zip"
        echo "  indiriliyor: $AD"
        curl -sSL --retry 5 --retry-delay 5 -o "$Z" "https://zenodo.org/records/15190811/files/$AD.zip?download=1"
        if [ -n "$MD5" ] && [ "$(md5sum "$Z" | cut -d' ' -f1)" != "$MD5" ]; then echo "MD5 TUTMADI: $Z"; exit 1; fi
        # licencja.html her zip'te yok (unzip bu durumda 11 döner); sesli komut dosyaları çıkarıldıktan sonra silinir
        # (Git Bash'teki unzip'te -x "*sekwencja*" eşleşmiyor)
        (cd kielce && unzip -q -o "$AD.zip" "$AD/OLYMPUSLS11/*" && { unzip -q -o "$AD.zip" "$AD/licencja.html" 2>/dev/null || true; } \
            && find "$AD" -iname "*sekwencja*" -delete && touch "$AD/.tamam")
        rm -f "$Z"
    done <<'LISTE'
X4_D1_MATRICE300
X4_D2_MAVIC3
X4_D3_MavicAir2S
X4_D4_MavicAir2
X4_D5_MavicMini2
X4_D6_Mavic2Pro
X4_D7_Mavic2Pro
X4_D8_Mavic3
X4_D9_Phantom4
X4_D10_Mavic2Zoom
X4_D11_MavicMini2
X6_D12_YuneecH520
X6_D13_YuneecH520ERTK
X6_D14_S900
X6_D15_X6D
X6_D16_Y6
X4_D17_Phantom4
LISTE
fi

echo "== DDL Surrey (kesilirse yeniden çalıştırın, bitenler atlanır)"
python "$BURASI/ddl_indir.py" "$HEDEF/ddl" --oran 0.35

echo "== DJI Flip 16 kanal (kayıt başına tek kanal; kesilirse yeniden çalıştırın)"
python "$BURASI/flip_indir.py" "$HEDEF/flip"

echo
du -sh "$HEDEF"/* 2>/dev/null || true
echo
echo "Sonraki adım:"
echo "  python training/acik_veri_hazirla.py --itu $HEDEF/itu/itu-aris-lab-acoustic-drone-dataset --svan $HEDEF/svan/audio --ddl $HEDEF/ddl --flip $HEDEF/flip$([ "$KIELCE" = 1 ] && echo " --kielce $HEDEF/kielce")"
