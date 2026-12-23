#!/usr/bin/env bash
# Kartta (ya da uzaktan erişimle) tek komutla ortam + hız + uçtan uca deneme.
# Kullanım (repo kökünden):  sudo bash takimlar/knowledge/src/kart_testi.sh
# Çıktılar: takimlar/knowledge/kart_sonuclari/<tarih-saat>/  (repoya girmez; README tablolarına aktarın)
set -eo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--on-kontrol" ) ]]; then
    echo "Kullanım: $0 [--on-kontrol]" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
[ -f /opt/t3-edgeai-env ] && source /opt/t3-edgeai-env
PY="$(command -v python3 || command -v python)"
CIKTI="kart_sonuclari/$(date +%Y%m%d_%H%M%S)"
mkdir -p kart_sonuclari
mkdir "$CIKTI"
exec > >(tee "$CIKTI/gunluk.txt") 2>&1

trap 'echo "HATA: satır $LINENO, günlük $CIKTI/gunluk.txt" >&2' ERR
echo "== Ortam"
git rev-parse HEAD 2>/dev/null || echo "Commit bilgisi alınamadı"
sha256sum model/drone_mn10.onnx model/artifacts/*.bin
uname -a
cat /etc/os-release 2>/dev/null | grep PRETTY
dpkg -l t3-gem-o1-edgeai 2>/dev/null | tail -1
"$PY" -c "import onnxruntime as o, numpy as n; print('onnxruntime', o.__version__, o.get_available_providers()); print('numpy', n.__version__)"
echo "artifacts: $(ls model/artifacts 2>/dev/null | wc -l) dosya"
echo "Ses cihazları:"; arecord -l 2>/dev/null || echo "  (arecord yok ya da cihaz yok)"
echo "LED'ler: $(ls /sys/class/leds 2>/dev/null | tr '\n' ' ')"

echo; echo "== Hız: TIDL ile CPU karşılaştırması"
"$PY" src/hiz_olcum.py --json "$CIKTI/hiz_olcum.json"

if [[ "${1:-}" == "--on-kontrol" ]]; then
    echo "Ön kontrol tamamlandı. Mikrofon akışı ve jüri paketi denenmedi. $CIKTI"
    exit 0
fi

"$PY" training/paket_kontrol.py
for sinif in drone drone_yok; do
    klipler=(test-seti/ornekler/"$sinif"/*.wav)
    "$PY" src/dinle.py --wav "${klipler[0]}" --kayit "$CIKTI/dinle_${sinif}.csv"
done

echo "== Varsayılan arka uç ve CPU"
"$PY" src/degerlendir.py --test-seti test-seti --cikti "$CIKTI/varsayilan" | tail -25
"$PY" src/degerlendir.py --test-seti test-seti --cikti "$CIKTI/cpu" --cpu | tail -3
"$PY" - "$CIKTI" <<'PY'
import csv, json, sys
from pathlib import Path
with open("test-seti/bilgi.csv", encoding="utf-8") as f:
    adlar = {r["dosya"] for r in csv.DictReader(f)}
for ad in ("varsayilan", "cpu"):
    d = Path(sys.argv[1]) / ad
    sonuc = json.loads((d / "sonuc.json").read_text(encoding="utf-8"))
    tahminler = json.loads((d / "tahminler.json").read_text(encoding="utf-8"))
    if (sonuc["ornek_sayisi"] != len(adlar) or len(tahminler) != len(adlar)
            or {t["dosya"] for t in tahminler} != adlar):
        raise SystemExit(f"{ad}: sonuçlar test listesiyle uyuşmuyor")
PY
echo "Kart betiği tamamlandı: $CIKTI. Jüri komutunu ayrıca çalıştırın."
