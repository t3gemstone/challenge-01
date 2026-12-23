#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=/opt/gemmetric-hdmi
[[ $EUID == 0 && $(uname -m) == aarch64 && -f /opt/t3-edgeai-env ]]
id gemstone >/dev/null
for tool in python3 systemctl; do command -v "$tool" >/dev/null; done
python3 -B -c 'import numpy,cv2,ctypes; ctypes.CDLL("libcairo.so.2")'
exec 9>/run/gemmetric-terminal.lock
flock -n 9 || { echo "Önce çalışan terminal denemesini Ctrl+C ile kapatın."; exit 1; }
install -d "$dest"/{src,model/artifacts,hdmi}
install -m 644 src/*.py src/o1_ortam.sh "$dest/src/"
install -m 644 model/*.onnx "$dest/model/"
install -m 644 model/artifacts/* "$dest/model/artifacts/"
install -m 644 hdmi/ekran.sh "$dest/hdmi/"
install -m 644 hdmi/gemmetric-hdmi.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable gemmetric-hdmi.service
systemctl restart gemmetric-hdmi.service
systemctl is-enabled gemmetric-hdmi.service
systemctl is-active gemmetric-hdmi.service
echo "V17.1 kuruldu. HDMI bağlandığında kamerayı seçip Enter’a basın."
