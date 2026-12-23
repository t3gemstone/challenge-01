#!/bin/bash
# Kurulu uygulamayı değiştirmeden bu kaynak kopyasıyla karşılaştırır.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=/opt/gemmetric-hdmi
unit=gemmetric-hdmi.service
files=(src/*.py src/o1_ortam.sh model/*.onnx model/artifacts/* hdmi/ekran.sh)
export LC_ALL=C
systemctl is-active --quiet "$unit"
systemctl is-enabled --quiet "$unit"
[[ "$(systemctl show "$unit" -p WorkingDirectory --value)" == "$dest" ]]
cmp "hdmi/$unit" "/etc/systemd/system/$unit"
diff -u <(printf '%s\n' "${files[@]}" | sort) \
        <(cd "$dest" && find . \( -type f -o -type l \) -printf '%P\n' | sort)
sha256sum "${files[@]}" | (cd "$dest" && sha256sum --quiet -c -)
echo "GemMetric etkin. Açılışta başlatma açık. ${#files[@]} dosya ve servis tanımı kaynakla aynı."
