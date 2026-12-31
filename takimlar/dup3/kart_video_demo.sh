#!/usr/bin/env bash
# Video demosu (30-90 sn, kesintisiz ekran kaydı sırasında kartta çalıştırılır). Bekleme yok, ~40-50 sn sürer.
#   bash kart_video_demo.sh          (4 klip: 2 normal, 2 arızalı)
#   bash kart_video_demo.sh --juri   (sonuna jüri testi özetini de ekler, +25 sn)
#   bash kart_video_demo.sh --uzun   (6 klip: 3 normal, 3 arızalı, farklı makineler; sonunda jüri testi; ~70-80 sn)
cd "$(dirname "$0")"; D="$PWD"; O=/tmp/vd_cikti.txt; : > $O
cal(){ if [ -f /opt/t3-edgeai-env ]; then sudo bash -c "source /opt/t3-edgeai-env >/dev/null 2>&1; cd $D; SES_TIDL=1 PYTHONNOUSERSITE=1 $1 2>&1"; else SES_TIDL=0 bash -c "$1 2>&1"; fi; }
echo "=============================================================="
echo " T3 Gemstone 3 - Ses ile makine arıza tespiti (Edge AI)"
echo " Kart: $(hostname)   $(date '+%d.%m.%Y %H:%M:%S')"
echo "=============================================================="; sleep 2
for tur in normal abnormal; do
  if [ $tur = normal ]; then echo; echo ">> NORMAL motor sesleri"; L="Healthy_M1_1400 Healthy_M2_1550"; [ "$1" = "--uzun" ] && L="$L Healthy_M3_1650"; else echo; echo ">> ARIZALI motor sesleri"; L="Ariza_b1f_00 Ariza_b1f_03"; [ "$1" = "--uzun" ] && L="$L Ariza_b2f_06"; fi
  for f in $L; do
    echo "--- $f.wav"; cal "python3 src/infer.py --wav test-seti/ses/$tur/$f.wav" | grep -E "Offloaded|\[normal|\[ANOMALI" | tee -a $O; sleep 1
  done
done
if [ "$1" = "--juri" ] || [ "$1" = "--uzun" ]; then echo; echo ">> Jüri testi (141 klip)"; cal "bash degerlendir.sh" | grep -E "metrik_degeri|fps|gecikme_ort|F1"; fi
echo; if grep -q "Offloaded Nodes - 56" $O; then echo "Çıkarım bu kartta, TIDL (C7x) hızlandırıcısı ile çalıştı."; else echo "Çıkarım bu kartta çalıştı."; fi
