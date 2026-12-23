#!/usr/bin/env bash
# Kart hazir mi? Tek komutla her seyi kontrol eder:  sudo bash src/kart_kontrol.sh
# Ciktinin tamamini kopyalayip yardim isteyebilirsiniz.
set -u
TAMAM="[ OK ]"; HATA="[HATA]"; UYARI="[UYAR]"
cd "$(dirname "$0")/.."

echo "=== 1) Sistem ==="
. /etc/os-release 2>/dev/null && echo "Isletim sistemi: $PRETTY_NAME"
uname -r
[ "$(id -u)" = "0" ] && echo "$TAMAM root" || echo "$HATA root degilsiniz (sudo ile calistirin)"
dpkg -l 2>/dev/null | awk '/t3-gem-o1-edgeai|t3-onnxruntime|arm-tidl/ {print "  paket:", $2, $3}'

echo "=== 2) /boot/uEnv.txt overlay'leri ==="
if grep -q "edgeai-apps" /boot/uEnv.txt 2>/dev/null; then echo "$TAMAM edgeai-apps overlay ekli"; else echo "$HATA k3-am67a-t3-gem-o1-edgeai-apps.dtbo overlays= satirinda yok"; fi
grep -o "csi[01]-[a-z0-9]*" /boot/uEnv.txt 2>/dev/null | sed "s/^/$TAMAM kamera overlay: /" || true
grep -q "csi" /boot/uEnv.txt 2>/dev/null || echo "$UYARI CSI kamera overlay'i yok (USB webcam kullanacaksaniz sorun degil)"
grep "^overlays=" /boot/uEnv.txt 2>/dev/null

echo "=== 3) Edge AI ortami ==="
if [ -f /opt/t3-edgeai-env ]; then
  set +u; source /opt/t3-edgeai-env >/dev/null 2>&1; set -u
  echo "$TAMAM /opt/t3-edgeai-env  SDK=${EDGEAI_SDK_VERSION:-?} SOC=${SOC:-?}"
else
  echo "$HATA /opt/t3-edgeai-env yok -> sudo apt install t3-gem-o1-edgeai"
fi
python3 - <<'PY'
import importlib
for m in ("numpy", "onnxruntime", "PIL", "yaml"):
    try:
        mod = importlib.import_module(m)
        print(f"[ OK ] python {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"[{'UYAR' if m in ('PIL', 'yaml') else 'HATA'}] python {m} yok ({e})")
try:
    import onnxruntime as ort
    p = ort.get_available_providers()
    print(("[ OK ] " if "TIDLExecutionProvider" in p else "[HATA] ") + "saglayicilar: " + ", ".join(p))
except Exception:
    pass
PY

echo "=== 4) Model ==="
ls -d /opt/model_zoo/*CL* 2>/dev/null | head -n 10 | sed 's/^/  zoo: /' || true
[ -d /opt/model_zoo ] || echo "$UYARI /opt/model_zoo yok"
if [ -f model/omurga/param.yaml ] || ls model/omurga/*/*.onnx >/dev/null 2>&1; then
  echo "$TAMAM model/omurga hazir ($(cat model/omurga/KAYNAK.txt 2>/dev/null))"
  du -sh model/omurga
else
  echo "$UYARI model/omurga yok -> sudo bash model/hazirla.sh"
fi
[ -f model/siniflandirici.npz ] && echo "$TAMAM model/siniflandirici.npz" || echo "$UYARI siniflandirici henuz egitilmedi"

echo "=== 5) Kamera ==="
ls -1 /dev/video* 2>/dev/null | sed 's/^/  /'
if [ -e /dev/video-imx708-cam0 ]; then
  echo "$TAMAM Camera Module 3 (IMX708) hazir: /dev/video-imx708-cam0 -> $(readlink -f /dev/video-imx708-cam0)"
else
  echo "$UYARI /dev/video-imx708-cam0 yok (Camera Module 3 icin: gemstone-o1-imx708/kur.sh + reboot)"
fi
dmesg 2>/dev/null | grep -i imx708 | tail -n 3 | sed 's/^/  dmesg: /'
[ -f /opt/imaging/imx708/linear/dcc_viss.bin ] && echo "$TAMAM IMX708 ISP ayar dosyalari var" || echo "$UYARI /opt/imaging/imx708 ayar dosyalari yok"
command -v gst-launch-1.0 >/dev/null && echo "$TAMAM gst-launch-1.0" || echo "$HATA gst-launch-1.0 yok"
for e in tiovxisp tiovxmultiscaler videoconvert videoscale v4l2src jpegdec; do
  gst-inspect-1.0 "$e" >/dev/null 2>&1 && echo "$TAMAM gst eleman: $e" || echo "$UYARI gst eleman yok: $e"
done

echo "=== 6) GPIO araclari (IR sensor icin, istege bagli) ==="
command -v gpiofind >/dev/null && echo "$TAMAM gpiod araclari var (gpioinfo ile hat adlari)" || echo "$UYARI gpiod araclari yok (sudo apt install gpiod)"

echo "=== 7) Ag ==="
hostname -I | sed 's/^/  IP: /'
echo "Bitti."
