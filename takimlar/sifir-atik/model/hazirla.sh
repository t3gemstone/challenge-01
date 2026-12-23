#!/usr/bin/env bash
# Kartta BIR KEZ calistirin (internet acik):  sudo bash model/hazirla.sh
# TI Model Zoo'daki, SDK 11.0 icin derlenmis hazir siniflandirma modelini model/omurga/ altina kopyalar.
# Bu klasor repoya eklenir (git add model/omurga); juri ayni dosyalari kullanir.
set -euo pipefail
cd "$(dirname "$0")"
HEDEF="omurga"
ZOO="/opt/model_zoo"
ADAYLAR=("ONR-CL-6360-regNetx-200mf")

if [ -f /opt/t3-edgeai-env ]; then
  # shellcheck disable=SC1091
  set +u; source /opt/t3-edgeai-env >/dev/null 2>&1 || true; set -u
fi
echo "SDK surumu: ${EDGEAI_SDK_VERSION:-bilinmiyor}  SOC: ${SOC:-bilinmiyor}"

bul() {
  for ad in "${ADAYLAR[@]}"; do
    [ -d "$ZOO/$ad" ] && { echo "$ZOO/$ad"; return 0; }
  done
  # baska bir ONNX siniflandirma modeli varsa onu al
  ls -d "$ZOO"/ONR-CL-* 2>/dev/null | head -n1 && return 0
  return 1
}

KAYNAK="$(bul || true)"
if [ -z "$KAYNAK" ]; then
  echo "$ZOO altinda hazir model yok; TI model indiricisi deneniyor..."
  if [ -x /opt/edgeai-gst-apps/download_models.sh ]; then
    (cd /opt/edgeai-gst-apps && ./download_models.sh -d ONR-CL-6360-regNetx-200mf) || \
    (cd /opt/edgeai-gst-apps && ./download_models.sh -d classification) || true
  fi
  KAYNAK="$(bul || true)"
fi
if [ -z "$KAYNAK" ]; then
  echo "HATA: Hazir siniflandirma modeli bulunamadi."
  echo "  ls /opt/model_zoo  ve  ls /opt/edgeai-gst-apps  ciktilarini gonderin."
  exit 1
fi

echo "Kaynak model: $KAYNAK"
rm -rf "$HEDEF"
cp -rL "$KAYNAK" "$HEDEF"
echo "$(basename "$KAYNAK")" > "$HEDEF/KAYNAK.txt"
echo "--- Kopyalanan dosyalar ---"
find "$HEDEF" -type f -printf "%8k KB  %p\n" | sort -k3
du -sh "$HEDEF"
[ -f "$HEDEF/param.yaml" ] || echo "UYARI: param.yaml yok (varsayilan on isleme kullanilacak)"
ls "$HEDEF"/artifacts >/dev/null 2>&1 || echo "UYARI: artifacts/ klasoru yok -> TIDL calismaz, CPU'ya duser!"
echo "Tamam. Simdi: git add model/omurga"
