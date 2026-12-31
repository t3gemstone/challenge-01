"""İndirilen veri setini klasör/dosya adındaki anahtar kelimelere göre normal/abnormal ayırır.

Önce --sadece-listele ile nasıl ayırdığına bakın; yanlışsa anahtar kelimeleri değiştirin.
  python3 training/veri_hazirla.py --kaynak veri/ham --cikti veri --sadece-listele
  python3 training/veri_hazirla.py --kaynak veri/ham --cikti veri
Çıktı: veri/egitim/normal/ (yalnızca sağlam)  ve  veri/test-seti/ses/{normal,abnormal}/
"""
import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

NORMAL = "healthy,normal,good,saglam,sağlam,intact,baseline"
ANORMAL = "fault,broken,damage,defect,failure,propeller,bearing,fracture,tight,loose,imbalance,bowed,rotor,stator,arıza,ariza,abnormal,anomal"
UZANTI = {".wav", ".csv"}


def sinifla(yol, kok, normal, anormal):
    ad = str(yol.relative_to(kok)).lower()
    if any(k in ad for k in anormal):
        return "abnormal"
    if any(k in ad for k in normal):
        return "normal"
    return "belirsiz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True)
    ap.add_argument("--cikti", default="veri")
    ap.add_argument("--normal-anahtar", default=NORMAL)
    ap.add_argument("--anormal-anahtar", default=ANORMAL)
    ap.add_argument("--test-orani", type=float, default=0.3, help="sağlam dosyaların teste ayrılan oranı")
    ap.add_argument("--max-test", type=int, default=250, help="test-seti sınıf başına en fazla dosya (şartname önerisi: toplam ≤500)")
    ap.add_argument("--sadece-listele", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    kok = Path(a.kaynak)
    n, an = [k.strip() for k in a.normal_anahtar.split(",")], [k.strip() for k in a.anormal_anahtar.split(",")]
    gruplar = {"normal": [], "abnormal": [], "belirsiz": []}
    for p in sorted(kok.rglob("*")):
        if p.is_file() and p.suffix.lower() in UZANTI:
            gruplar[sinifla(p, kok, n, an)].append(p)
    for g, l in gruplar.items():
        print(f"{g}: {len(l)} dosya", "| örnek:", [str(x.relative_to(kok)) for x in l[:3]])
    print("uzantılar:", Counter(p.suffix.lower() for l in gruplar.values() for p in l))
    if a.sadece_listele:
        return
    rng = random.Random(a.seed)
    rng.shuffle(gruplar["normal"]); rng.shuffle(gruplar["abnormal"])
    nt = int(len(gruplar["normal"]) * a.test_orani)
    test_n, egitim_n = gruplar["normal"][:nt][:a.max_test], gruplar["normal"][nt:]
    test_a = gruplar["abnormal"][:a.max_test]
    cikti = Path(a.cikti)
    for hedef, liste in [("egitim/normal", egitim_n), ("test-seti/ses/normal", test_n), ("test-seti/ses/abnormal", test_a)]:
        (cikti / hedef).mkdir(parents=True, exist_ok=True)
        for p in liste:
            shutil.copy(p, cikti / hedef / (str(p.relative_to(kok)).replace("/", "__").replace("\\", "__")))
        print(f"{hedef}: {len(liste)} dosya")
    print("UYARI: aynı motordan/kayıttan gelen dosyalar hem eğitimde hem testte olabilir; sonuç iyimser çıkabilir.")


if __name__ == "__main__":
    main()
