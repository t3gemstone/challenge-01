#!/usr/bin/env bash
# EfficientAT'in AudioSet ön eğitimli ağırlıklarını indirir ve SHA256 ile doğrular (MIT lisansı).
# Kaynak: https://github.com/fschmid56/EfficientAT/releases/tag/v0.0.1
#   mn05_as  : öğrenci (kartta çalışacak model) için başlangıç, 0.5x MobileNetV3
#   mn10_as  : alternatif öğrenci, 1.0x
#   mn40_as_ext : öğretmen (yalnızca eğitimde, knowledge distillation için), 4.0x
# Varsayılan hedef: repo/../data/agirliklar  (VERI_DIZINI ile değiştirilebilir)
set -euo pipefail
BETIK_DIZINI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_KOKU="$(cd "$BETIK_DIZINI/../../.." && pwd)"
VERI_DIZINI="${VERI_DIZINI:-$(dirname "$REPO_KOKU")/data}"
HEDEF="$VERI_DIZINI/agirliklar"; mkdir -p "$HEDEF"
URL=https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1
while read -r ad sha; do
    if [[ -f "$HEDEF/$ad" ]] && echo "$sha  $HEDEF/$ad" | sha256sum -c --quiet 2>/dev/null; then
        echo "[$ad] zaten var"; continue
    fi
    echo "[$ad] indiriliyor..."
    curl -L --fail -o "$HEDEF/$ad" "$URL/$ad"
    echo "$sha  $HEDEF/$ad" | sha256sum -c --quiet
done <<'LISTE'
mn05_as_mAP_443.pt 97f00bb717ce957dbdf60c26d4de8b161dd7c2593fbe6424859fad7e5569fd7f
mn10_as_mAP_471.pt 0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e
mn40_as_ext_mAP_487.pt ef631a07d8de8c706e66a9425925af50e0e00d634ff39c08f82d5bc1b6fe431a
LISTE
echo "Ağırlıklar: $HEDEF"
