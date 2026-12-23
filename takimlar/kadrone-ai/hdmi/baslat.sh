#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --liste || ${1:-} == --help ]]; then
    exec /usr/bin/python3 -B src/kaynaklar.py "$@"
fi
[[ $EUID == 0 ]] || { echo "sudo bash hdmi/baslat.sh ile çalıştırın."; exit 1; }
[[ -f /opt/t3-edgeai-env && $(uname -m) == aarch64 ]] || { echo "Gemstone O1 Edge AI ortamı bulunamadı."; exit 1; }
[[ -c /dev/fb0 ]] && grep -qx connected /sys/class/drm/card0-HDMI-A-1/status || { echo "O1'e HDMI monitör bağlayıp tekrar deneyin."; exit 1; }
exec 9>/run/gemmetric-terminal.lock
flock -n 9 || { echo "Başka bir terminal oturumu çalışıyor."; exit 1; }
# Kullanıcının göreli video dosyasını betiğin çağrıldığı dizine göre çöz.
if [[ ${1:-} == --video && $# == 2 && $2 != /* ]]; then set -- --video "$OLDPWD/$2"; fi
source /opt/t3-edgeai-env
source src/o1_ortam.sh
export GEMMETRIC_TERMINAL=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -c 'import numpy,cv2,onnxruntime,ctypes; ctypes.CDLL("libcairo.so.2")'
if systemctl is-active --quiet gemmetric-hdmi.service; then
    echo "Kurulu HDMI servisi oturum boyunca duracak. Çıkışta yeniden başlayacak."
    trap 'systemctl start gemmetric-hdmi.service' EXIT
    systemctl stop gemmetric-hdmi.service
fi
echo "Kamera görüntüsü O1 HDMI ekranında. Kamera menüsünde oklarla seçip Enter’a basın."
echo "USB klavye veya fare ile ekrandaki adımları izleyin. Ctrl+C ile çıkın."
echo "SSH üzerinden F4–F9 yerine 4–9 kullanın. wasd ince, WASD hızlı hareket eder."
echo "Enter elle seçim ve onay | Oklar hareket | Backspace geri | Tab kenar listesi"
echo "5 elle seçim | 6 kenar görünümü | 8 seç/onayla | 7 geri | 4 hizala | 9 baştan"
/usr/bin/python3 -u src/hdmi.py "$@"
