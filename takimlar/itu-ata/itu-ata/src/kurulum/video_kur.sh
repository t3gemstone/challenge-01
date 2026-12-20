#!/bin/bash
# Gemstone O1 + IMX219: donanim kodlayici (wave5) ile video kayit ve canli yayin komutlari
# Kullanim:  sudo bash video_kur.sh
# Kurulan komutlar:
#   sudo kamera-kaydet [saniye] [kbps] [h264|h265]     -> ~/Desktop/test.mkv
#   sudo kamera-yayin  <laptop_ip> [port] [kbps] [h264|h265] [ts|rtp]   -> canli yayin (varsayilan MPEG-TS)
set -e
if [ "$(id -u)" != "0" ]; then echo "sudo ile calistir: sudo bash video_kur.sh"; exit 1; fi

# Ortak kamera kaynagi: sensor 1640x1232 RAW10 -> TI ISP -> NV12 -> donanim olcekleyici 1280x960
cat > /usr/local/bin/kamera-kaynak.inc <<'INC'
KAYNAK="v4l2src device=/dev/video-imx219-cam0 io-mode=dmabuf-import ! \
 queue leaky=2 max-size-buffers=2 ! video/x-bayer,width=1640,height=1232,format=rggb10,framerate=30/1 ! \
 tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI \
   dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss_10b_1640x1232.bin format-msb=9 \
   sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a_10b_1640x1232.bin \
   sink_0::device=/dev/v4l-imx219-subdev0 ! \
 video/x-raw,format=NV12 ! tiovxmultiscaler ! video/x-raw,width=1280,height=960"
kodlayici() {  # $1=h264|h265  $2=kbps
  local bps=$(( $2 * 1000 ))
  if [ "$1" = "h264" ]; then
    echo "v4l2h264enc extra-controls=\"controls,frame_level_rate_control_enable=1,video_bitrate=${bps},video_gop_size=30\" ! video/x-h264,profile=main ! h264parse config-interval=-1"
  else
    echo "v4l2h265enc extra-controls=\"controls,frame_level_rate_control_enable=1,video_bitrate=${bps},video_gop_size=30\" ! h265parse config-interval=-1"
  fi
}
INC

cat > /usr/local/bin/kamera-kaydet <<'SH'
#!/bin/bash
# sudo kamera-kaydet [saniye=10] [kbps=6000] [h264|h265=h265]
SN=${1:-10}; KBPS=${2:-6000}; KOD=${3:-h265}
/usr/local/bin/kamera-hazirla || exit 1
. /opt/t3-edgeai-env >/dev/null 2>&1
. /usr/local/bin/kamera-kaynak.inc
OUT=/home/gemstone/Desktop/test.mkv
N=$(( SN * 30 ))
echo "Kayit: ${SN} sn, ${KBPS} kbps, ${KOD}, 1280x960 -> $OUT"
eval gst-launch-1.0 -e ${KAYNAK/v4l2src /v4l2src num-buffers=$N } ! \
  $(kodlayici $KOD $KBPS) ! matroskamux ! filesink location=$OUT
ls -lh $OUT && echo "Ortalama bitrate (kbps): $(( $(stat -c %s $OUT) * 8 / SN / 1000 ))"
SH

cat > /usr/local/bin/kamera-yayin <<'SH'
#!/bin/bash
# sudo kamera-yayin <laptop_ip> [port=5600] [kbps=4000] [h264|h265=h264] [ts|rtp=ts]
#   ts : MPEG-TS/UDP  -> VLC'de "udp://@:5600" (onbellek 150 ms)
#   rtp: RTP/UDP      -> VLC'de gemstone.sdp, ileride wfb-ng icin
[ -z "$1" ] && { echo "Kullanim: sudo kamera-yayin <laptop_ip> [port] [kbps] [h264|h265] [ts|rtp]"; exit 1; }
IP=$1; PORT=${2:-5600}; KBPS=${3:-4000}; KOD=${4:-h264}; FMT=${5:-ts}
/usr/local/bin/kamera-hazirla || exit 1
. /opt/t3-edgeai-env >/dev/null 2>&1
. /usr/local/bin/kamera-kaynak.inc
if [ "$FMT" = "rtp" ]; then
  PAY=rtph264pay; [ "$KOD" = "h265" ] && PAY=rtph265pay
  PAKET="$PAY config-interval=1 pt=96 mtu=1400"
else
  PAKET="mpegtsmux alignment=7"
fi
echo "Yayin: $IP:$PORT  ${KBPS} kbps  ${KOD}  ${FMT}  1280x960  (durdurmak: Ctrl+C)"
eval gst-launch-1.0 $KAYNAK ! $(kodlayici $KOD $KBPS) ! $PAKET ! udpsink host=$IP port=$PORT sync=false
SH

chmod +x /usr/local/bin/kamera-kaydet /usr/local/bin/kamera-yayin
echo "TAMAM. Dene:  sudo kamera-kaydet"
