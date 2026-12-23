#!/bin/bash
set -e
cd /opt/gemmetric-hdmi
while [[ ! -c /dev/fb0 ]] || ! grep -qx connected /sys/class/drm/card0-HDMI-A-1/status; do sleep 2; done
source /opt/t3-edgeai-env
source src/o1_ortam.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 -u src/hdmi.py --sec
