"""fsd50k_indir.py ile inen kalibrasyon ve test kliplerini kayıt havuzuna ve oturumlar.csv'ye ekler.

* Her klip ayrı bir oturumdur: `fsd-<freesound_id>`. Sınıf adı FSD grubudur (motor_makine, tasit, doga_hava,
  insan_hareket, ev_gundelik, uyari_muzik); hepsi `drone_yok` sayılır. Test sonuçlarında her grup ayrı
  "alarm_orani_<grup>" olarak raporlanır.
* Konuşma taramasında (AudioSet konuşma sınıfları, 10 s parçalar) bir parçası eşiği geçen klip eklenmez.
* Kayıtçı ayrımı fsd50k_indir.py'dedir: kalibrasyon dev bölümünün ayrılmış kayıtçılarından, test eval
  bölümünden gelir. Eğitim klipleri buraya eklenmez; ek_negatif.py paketiyle yalnız eğitimde kullanılır.

  python training/fsd50k_kaydet.py --fsd <VERI>/fsd --konusma tarama.json [--esik-kal 0.5 --esik-test 0.3]
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

from kayitlar import KAYIT_DIZINI, OTURUM_DOSYASI, oturumlari_oku

TARIH = "20201001_000000"  # FSD50K yayın tarihi; dosya adı biçimi için


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fsd", required=True, type=Path)
    ap.add_argument("--konusma", required=True, type=Path, help="anahtarlar <bolum>/<id>.wav")
    ap.add_argument("--esik-kal", type=float, default=0.5)
    ap.add_argument("--esik-test", type=float, default=0.3)
    a = ap.parse_args()
    tarama = json.loads(a.konusma.read_text(encoding="utf-8"))
    mevcut = oturumlari_oku()
    satirlar, atlanan = [], []
    for r in csv.DictReader((a.fsd / "liste.csv").open(encoding="utf-8")):
        if r["bolum"] not in ("kalibrasyon", "test"):
            continue
        anahtar = f"{r['bolum']}/{r['id']}.wav"
        if anahtar not in tarama:
            raise SystemExit(f"Konuşma taramasında yok: {anahtar}")
        esik = a.esik_kal if r["bolum"] == "kalibrasyon" else a.esik_test
        if max(tarama[anahtar]) > esik:
            atlanan.append(anahtar)
            continue
        oturum = f"fsd-{r['id']}"
        hedef = KAYIT_DIZINI / r["grup"] / f"{r['grup']}_{oturum}_{TARIH}.wav"
        # Oturum CSV'de olsa bile (başka bilgisayarda yeniden indirme) ses dosyası eksikse kopyalanır.
        if not hedef.exists():
            hedef.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a.fsd / anahtar, hedef)
        if (r["grup"], oturum) in mevcut:
            continue
        satirlar.append([r["grup"], oturum, r["bolum"], "", "freesound", "fsd50k",
                         f"FSD50K doi:10.5281/zenodo.4060432, Freesound {r['adres']}, {r['lisans']}, "
                         f"kayıtçı {r['kayitci']}, \"{r['baslik']}\""])
    with OTURUM_DOSYASI.open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(satirlar)
    print(f"Eklenen {len(satirlar)} oturum, konuşma nedeniyle atlanan {len(atlanan)}")


if __name__ == "__main__":
    main()
