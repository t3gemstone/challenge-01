"""Teslim edilen test paketini ham kayıtlardan yeniden üretir ve mevcut WAV'larla bayt bayt karşılaştırır.

Test paketi aşamalı oluşturuldu (185 + 217 + 10 klip, iki klip sonradan çıkarıldı). Bu araç seçimi tekrar
yapmaz; `docs/atiflar.csv` içindeki her klibin özgün kaydını (`yerel_kayit`) ve başlangıç saniyesini
(`baslangic_sn`) kullanarak aynı kesiti `test_seti_olustur.py` ile aynı dönüşümle yazar.

  python training/test_seti_yeniden.py [--hedef <yeni_dizin>]

Ham kayıtlar VERI_DIZINI/kayitlar/<alt_tur>/ altında olmalı (veri hazırlama betikleriyle oluşur).
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cikarim import wav_oku  # noqa: E402
from kayitlar import KAYIT_DIZINI  # noqa: E402
from test_seti_olustur import SR, wav_yaz  # noqa: E402

TAKIM = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hedef", type=Path, help="yeniden üretilen WAV'ların yazılacağı yeni dizin (isteğe bağlı)")
    a = ap.parse_args()
    bilgi = {r["dosya"]: r for r in csv.DictReader((TAKIM / "test-seti/bilgi.csv").open(encoding="utf-8"))}
    atif = list(csv.DictReader((TAKIM / "docs/atiflar.csv").open(encoding="utf-8")))
    if a.hedef and a.hedef.exists():
        ap.error("Hedef dizin boş ve yeni olmalı")
    ayni, farkli, eksik = 0, [], []
    onbellek = {}
    for r in atif:
        dosya = r["dosya"].removeprefix("test-seti/ornekler/")
        b = bilgi.get(dosya)
        kaynak = KAYIT_DIZINI / b["alt_tur"] / r["yerel_kayit"] if b else None
        if not b or not kaynak.exists():
            eksik.append(dosya)
            continue
        if kaynak not in onbellek:
            onbellek = {kaynak: wav_oku(kaynak)}
        bas = round(float(r["baslangic_sn"]) * SR)
        parca = onbellek[kaynak][bas:bas + round(float(b["sure_sn"]) * SR)]
        hedef = (a.hedef or TAKIM / ".yeniden_gecici") / dosya
        hedef.parent.mkdir(parents=True, exist_ok=True)
        wav_yaz(hedef, parca)
        yeni = hashlib.sha256(hedef.read_bytes()).hexdigest()
        eski = hashlib.sha256((TAKIM / "test-seti/ornekler" / dosya).read_bytes()).hexdigest()
        (ayni := ayni + 1) if yeni == eski else farkli.append(dosya)
        if not a.hedef:
            hedef.unlink()
    if not a.hedef:
        import shutil
        shutil.rmtree(TAKIM / ".yeniden_gecici", ignore_errors=True)
    print(f"Bayt bayt aynı: {ayni} / {len(atif)}; farklı: {len(farkli)}; ham kaydı eksik: {len(eksik)}")
    for d in farkli[:10] + eksik[:10]:
        print("  ", d)
    raise SystemExit(int(bool(farkli or eksik) or len(atif) != len(bilgi)))


if __name__ == "__main__":
    main()
