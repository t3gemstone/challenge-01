#!/bin/bash
# Gemstone O1 + IMX219 kamera kurulumu, surum 3 (1640x1232 - calisan son hal, 4 Aralik 2026)
# T3'un camera-isp-sdk kaynaklarina gore hazirlandi.
# Kullanim:  sudo bash kamera_kur_v3.sh   (bitince: sudo reboot)
set -e
if [ "$(id -u)" != "0" ]; then echo "sudo ile calistir: sudo bash kamera_kur_v3.sh"; exit 1; fi

echo "== 1/5 Paketler (t3-edgeai-dev dahil) =="
apt-get update || true
apt-get install -y t3-gem-o1-edgeai device-tree-compiler v4l-utils i2c-tools gpiod \
  || echo "UYARI: paketler kurulamadi (internet?)"
# t3-edgeai-dev sadece varsa kurulur (adi T3 belgelerinde tutarsiz)
if apt-cache policy t3-edgeai-dev 2>/dev/null | grep -q "Candidate: [0-9]"; then
  apt-get install -y t3-edgeai-dev || true
else
  echo "   (t3-edgeai-dev paketi depoda yok, atlandi)"
fi

echo "== 2/5 Yedek (guc-kararli) IMX219 overlay'i derleniyor (varsayilan olarak YUKLENMEZ) =="
cat > /tmp/csi0-imx219pwr.dts <<'DTS'
/dts-v1/;
/plugin/;
&{/} {
 imx219_xclk_csi0: imx219_xclk_csi0 {
  compatible = "fixed-clock";
  #clock-cells = <0>;
  clock-frequency = <24000000>;
 };
 imx219_pwr_csi0: imx219_pwr_csi0 {
  compatible = "regulator-fixed";
  regulator-name = "imx219-cam-pwr";
  regulator-min-microvolt = <3300000>;
  regulator-max-microvolt = <3300000>;
  pinctrl-names = "default";
  pinctrl-0 = <&csi0_gpio_pins_default>;
  gpio = <&mcu_gpio0 15 0>;
  enable-active-high;
  startup-delay-us = <300000>;
  regulator-always-on;
  regulator-boot-on;
 };
};
&main_i2c2 {
 imx219_csi0: sensor@10 {
  compatible = "sony,imx219";
  reg = <0x10>;
  clocks = <&imx219_xclk_csi0>;
  clock-names = "xclk";
  VANA-supply = <&imx219_pwr_csi0>;
  VDIG-supply = <&imx219_pwr_csi0>;
  VDDL-supply = <&imx219_pwr_csi0>;
  port {
   cam_sensor_ep_csi0: endpoint {
    remote-endpoint = <&cam_rx_ep_csi0>;
    link-frequencies = /bits/ 64 <456000000>;
    clock-lanes = <0>;
    data-lanes = <1 2>;
   };
  };
 };
};
&main_i2c2 {
 #address-cells = <1>;
 #size-cells = <0>;
 status = "okay";
 pinctrl-names = "default";
 pinctrl-0 = <&main_i2c2_pins_default>;
 clock-frequency = <100000>;
};
&mcu_gpio0 {
 status = "okay";
};
&cdns_csi2rx0 {
 ports {
  #address-cells = <1>;
  #size-cells = <0>;
  port@0 {
   reg = <0>;
   status = "okay";
   cam_rx_ep_csi0: endpoint {
    remote-endpoint = <&cam_sensor_ep_csi0>;
    bus-type = <4>;
    clock-lanes = <0>;
    data-lanes = <1 2>;
   };
  };
 };
};
&ti_csi2rx0 {
 status = "okay";
};
&dphy0 {
 status = "okay";
};
&{/chosen} {
 overlays {
  k3-am67a-t3-gem-o1-csi0-imx219pwr.kernel = "camera-isp-sdk 0.1.0";
 };
};
DTS
dtc -@ -q -I dts -O dtb -o /boot/overlays/k3-am67a-t3-gem-o1-csi0-imx219pwr.dtbo /tmp/csi0-imx219pwr.dts
echo "   /boot/overlays/k3-am67a-t3-gem-o1-csi0-imx219pwr.dtbo hazir"

echo "== 3/5 /boot/uEnv.txt (yedek aliniyor) =="
cp /boot/uEnv.txt /boot/uEnv.txt.yedek.$(date +%Y%m%d-%H%M%S)
# Eski kamera overlay'lerini ve ayri I2C overlay'ini cikar (tam yol yazilmissa da)
sed -i '/^overlays=/ s#[^ =]*k3-am67a-t3-gem-o1-csi0-imx219\.dtbo##g' /boot/uEnv.txt
sed -i '/^overlays=/ s#[^ =]*t3-gem-o1-i2c2-100k\.dtbo##g' /boot/uEnv.txt
sed -i '/^overlays=/ s#[^ =]*k3-am67a-t3-gem-o1-csi0-imx219pwr\.dtbo##g' /boot/uEnv.txt
grep -q "^overlays=.*k3-am67a-t3-gem-o1-edgeai-apps.dtbo" /boot/uEnv.txt || \
  sed -i '/^overlays=/ s/$/ k3-am67a-t3-gem-o1-edgeai-apps.dtbo/' /boot/uEnv.txt
# Calisan duzen: T3'un ORIJINAL overlay'i. Yedek overlay'i denemek icin
# sudo OVERLAY=pwr bash kamera_kur_v3.sh  seklinde calistir.
if [ "${OVERLAY:-orijinal}" = "pwr" ]; then KAM=k3-am67a-t3-gem-o1-csi0-imx219pwr.dtbo; else KAM=k3-am67a-t3-gem-o1-csi0-imx219.dtbo; fi
sed -i "/^overlays=/ s/\$/ $KAM/" /boot/uEnv.txt
sed -i '/^overlays=/ s/  */ /g; /^overlays=/ s/= /=/' /boot/uEnv.txt
grep -q "^overlays=" /boot/uEnv.txt || echo "overlays=k3-am67a-t3-gem-o1-edgeai-apps.dtbo $KAM" >> /boot/uEnv.txt
echo "   Yeni satir:"; grep ^overlays= /boot/uEnv.txt

echo "== 4/5 Yardimci komutlar =="
cat > /usr/local/bin/kamera-hazirla <<'SH'
#!/bin/bash
# Kamera surucuye bagli degilse birkac kez dene
for i in 1 2 3 4 5; do
  [ -e /sys/bus/i2c/drivers/imx219/5-0010 ] && break
  echo 5-0010 > /sys/bus/i2c/drivers/imx219/bind 2>/dev/null || true
  sleep 2
done
[ -e /sys/bus/i2c/drivers/imx219/5-0010 ] || { echo "HATA: kamera bagli degil (dmesg | grep imx219)"; exit 1; }
MD=/dev/media0
FMT="SRGGB10_1X10/1640x1232 field:none"
media-ctl -d $MD -V "\"imx219 5-0010\":0 [fmt:${FMT}]"
media-ctl -d $MD -V "\"cdns_csi2rx.30101000.csi-bridge\":0/0 [fmt:${FMT}]"
media-ctl -d $MD -V "\"30102000.ticsi2rx\":0/0 [fmt:${FMT}]"
VIDEO=$(media-ctl -d $MD -e "30102000.ticsi2rx context 0")
SUBDEV=$(media-ctl -d $MD -e "imx219 5-0010")
ln -sf "$VIDEO"  /dev/video-imx219-cam0
ln -sf "$SUBDEV" /dev/v4l-imx219-subdev0
printf "VIDEO=%s\nSUBDEV=%s\n" "$VIDEO" "$SUBDEV" > /run/kamera.env
echo "Kamera hazir: $VIDEO  $SUBDEV  (1640x1232 RAW10)"
SH
chmod +x /usr/local/bin/kamera-hazirla

cat > /usr/local/bin/kamera-test <<'SH'
#!/bin/bash
/usr/local/bin/kamera-hazirla || exit 1
echo "Ham veri testi: <<<< akmali, sonda ~30 fps yazmali. Takilirsa Ctrl+C."
timeout 15 v4l2-ctl -d /dev/video-imx219-cam0 --set-fmt-video=width=1640,height=1232,pixelformat=RG10 \
  --stream-mmap --stream-count=90
echo "--- son mesajlar ---"; dmesg | grep -i -E "imx219|csi|arbitration" | tail -6
SH
chmod +x /usr/local/bin/kamera-test

cat > /usr/local/bin/kamera-foto <<'SH'
#!/bin/bash
/usr/local/bin/kamera-hazirla || exit 1
. /opt/t3-edgeai-env >/dev/null 2>&1
OUT=/home/gemstone/Desktop/kamera.jpg
gst-launch-1.0 -e v4l2src device=/dev/video-imx219-cam0 io-mode=dmabuf-import num-buffers=90 ! \
  queue leaky=2 ! video/x-bayer,width=1640,height=1232,format=rggb10,framerate=30/1 ! \
  tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI \
    dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss_10b_1640x1232.bin format-msb=9 \
    sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a_10b_1640x1232.bin \
    sink_0::device=/dev/v4l-imx219-subdev0 ! \
  video/x-raw,format=NV12 ! jpegenc quality=95 ! multifilesink location=$OUT max-files=1 && echo "Foto: $OUT"
SH
chmod +x /usr/local/bin/kamera-foto

cat > /usr/local/bin/kamera-goster <<'SH'
#!/bin/bash
/usr/local/bin/kamera-hazirla || exit 1
. /opt/t3-edgeai-env >/dev/null 2>&1
echo "Canli goruntu. Kapatmak icin Ctrl+C."
gst-launch-1.0 v4l2src device=/dev/video-imx219-cam0 io-mode=dmabuf-import ! \
  queue leaky=2 ! video/x-bayer,width=1640,height=1232,format=rggb10,framerate=30/1 ! \
  tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI \
    dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss_10b_1640x1232.bin format-msb=9 \
    sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a_10b_1640x1232.bin \
    sink_0::device=/dev/v4l-imx219-subdev0 ! \
  video/x-raw,format=NV12 ! videoconvert ! autovideosink sync=false
SH
chmod +x /usr/local/bin/kamera-goster

echo "== 5/5 Acilis servisi =="
systemctl disable imx219-bind.service 2>/dev/null || true
cat > /etc/systemd/system/kamera-hazirla.service <<'UNIT'
[Unit]
Description=IMX219 kamerayi hazirla
After=multi-user.target
[Service]
Type=oneshot
ExecStart=/usr/local/bin/kamera-hazirla
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable kamera-hazirla.service

echo
echo "TAMAM. Simdi: sudo reboot"
echo "Acilinca sirayla: sudo bash kamera_teshis.sh | sudo kamera-test | sudo kamera-foto | sudo kamera-goster"
