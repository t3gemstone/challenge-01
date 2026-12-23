"""Karar kuralını (eşik, ortalama süresi) ayrılmış BÜTÜN doğrulama seslerinde seçer (esik_analizi.py'nin geniş hali).

Neden: açık verinin kalibrasyon bölümünde drone yalnızca iki kaynaktan geliyor, drone olmayan ses ise 1-2 dakika.
Burada eğitimde kullanılmamış şu sesler birlikte kullanılır (TEST OTURUMLARI ASLA):
  drone     : oturumlar.csv kalibrasyon (kaynak başına: itu, kie) + DADS uzun kayıtlarının doğrulama dosyaları
  drone yok : kalibrasyon ortam sesi + ESC-50 fold 5 + Freesound ev aletleri (doğrulama yazarları)
Sesler 10 s'lik kliplere bölünür, kart uygulamasının kuralı uygulanır. Oranlar kaynak / sınıf başına eşit
ağırlıkla ortalanır (saatlerce süren bir kaynak diğerlerini bastırmasın).
"demo" sütunu: aynı drone kliplerinin telefon hoparlörü + oda yankısından geçmiş hali (benzetim, kosullar.py).

Seçim: ortalama yanlış alarm <= --hedef-far olan kurallar içinde (drone + demo) / 2 yakalaması en yüksek olan.

Kullanım: python training/esik_havuz.py <kontrol_noktasi.pt> [...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import kosullar  # noqa: E402
from cikarim import klip_alarmi  # noqa: E402
from egit import DRONE_KAYNAKLARI, HAZIR, VERI, dogrulama_mi, model_kur, tahmin  # noqa: E402
from ozellik_torch import LogMel  # noqa: E402

KLIP = 20  # 10 s
ESIKLER = [round(x, 2) for x in np.arange(0.3, 0.96, 0.05)]
ORTALAMALAR = [1.0, 2.0, 3.0, 4.0, 5.0]


def kliplere_bol(x, kayit_no, en_kisa, en_fazla, rng):
    """Aynı kaydın ardışık parçalarından en çok 10 s'lik klipler; kaynak başına en fazla `en_fazla` klip."""
    out = []
    for k in np.unique(kayit_no):
        i = np.flatnonzero(kayit_no == k)
        for b in range(0, len(i), KLIP):
            if len(i[b:b + KLIP]) >= en_kisa:
                out.append(i[b:b + KLIP])
    if len(out) > en_fazla:
        out = [out[j] for j in np.sort(rng.choice(len(out), en_fazla, replace=False))]
    return [np.asarray(x[i]) for i in out]


def havuz(en_fazla=300):
    rng = np.random.default_rng(0)
    drone, yok = {}, {}
    kx, km = np.load(HAZIR / "kayit.npy", mmap_mode="r"), np.load(HAZIR / "kayit_meta.npz")
    # drone: kaynak (itu, kie, ddl, flip); drone yok: sınıf/kaynak (ortam/flip, fan/hiz1_uzak ...)
    kaynak = np.array([o.split("/", 1)[1].split("-")[0] if o.startswith("drone/") else o.split("-")[0]
                       for o in km["oturum_adlari"]])[km["oturum"]]
    for poz, hedef in ((True, drone), (False, yok)):
        for ad in np.unique(kaynak[km["kalibrasyon"] & (km["pozitif"] == poz)]):
            s = np.flatnonzero(km["kalibrasyon"] & (km["pozitif"] == poz) & (kaynak == ad))
            hedef[str(ad)] = kliplere_bol(kx[s], km["oturum"][s], KLIP, en_fazla, rng)
    no = np.load(HAZIR / "dads_drone_no.npy")
    lo, hi = DRONE_KAYNAKLARI["B_uzun"]
    s = np.flatnonzero((no >= lo) & (no <= hi) & dogrulama_mi(no, "drone"))
    drone["dads_uzun"] = kliplere_bol(np.load(HAZIR / "dads_drone.npy", mmap_mode="r")[s], no[s], KLIP, en_fazla, rng)
    em = np.load(HAZIR / "esc50_meta.npz")
    s = np.flatnonzero(em["fold"] == 5)
    yok["esc50"] = kliplere_bol(np.load(HAZIR / "esc50.npy", mmap_mode="r")[s], em["klip"][s], 6, 10 ** 9, rng)
    fm = np.load(HAZIR / "freesound_meta.npz")
    for k, ad in enumerate(fm["sinif_adlari"]):
        s = np.flatnonzero((fm["yazar"] % 5 == 0) & (fm["sinif"] == k))
        yok[str(ad)] = kliplere_bol(np.load(HAZIR / "freesound.npy", mmap_mode="r")[s], fm["klip"][s], KLIP, en_fazla, rng)
    demo = {}
    for ad, klipler in drone.items():
        demo[ad] = []
        for c in klipler:
            x = kosullar.hoparlor(c.reshape(-1).astype(np.float32) / 32768)
            x = kosullar.yanki(x, float(rng.uniform(0.3, 0.8)), rng)
            x = kosullar.seviye(x, float(rng.uniform(-30, -10)))
            demo[ad].append((x * 32767).astype(np.int16).reshape(c.shape))
    return {"drone": drone, "demo": demo, "yok": yok}


def izinli_havuz(dizin, en_fazla=300):
    from izinli import yukle
    x, kal, poz, kaynak, dosya, veri_id = yukle(dizin)
    h = {"drone": {}, "yok": {}}
    rng = np.random.default_rng(0)
    for etiket, ad in ((True, "drone"), (False, "yok")):
        maske = kal & (poz == etiket)
        for k in np.unique(kaynak[maske]):
            sec = maske & (kaynak == k)
            klipler = kliplere_bol(x[sec], dosya[sec], KLIP, en_fazla, rng)
            if klipler:
                h[ad][str(k)] = klipler
        if not h[ad]:
            raise SystemExit(f"10 saniyelik kalibrasyon klibi bulunamadı: {ad}")
    return h, veri_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modeller", nargs="+", type=Path)
    ap.add_argument("--hedef-far", type=float, default=0.01)
    ap.add_argument("--izinli", help="Yalnız onaylı kalibrasyon oturumları")
    a = ap.parse_args()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logmel = LogMel().to(cihaz)
    h, veri_id = izinli_havuz(a.izinli) if a.izinli else (havuz(), None)
    print("klip sayısı:", {g: {k: len(v) for k, v in d.items()} for g, d in h.items() if g != "demo"})
    for yol in a.modeller:
        ck = torch.load(yol, map_location="cpu", weights_only=True)
        if ck.get("veri_id") != veri_id:
            raise SystemExit("Model ile kalibrasyon paketi uyuşmuyor")
        m = model_kur(ck["model_adi"])
        m.load_state_dict(ck["agirliklar"])
        m.to(cihaz).eval()
        p = {}
        for g, d in h.items():
            p[g] = {}
            for ad, klipler in d.items():
                t = tahmin(m, logmel, torch.from_numpy(np.concatenate(klipler)), cihaz)
                p[g][ad] = np.split(t, np.cumsum([len(c) for c in klipler])[:-1])
        satirlar = []
        for o in ORTALAMALAR:
            for e in ESIKLER:
                r = {g: {ad: float(np.mean([klip_alarmi(x, e, o)[0] for x in v])) for ad, v in d.items()}
                     for g, d in p.items()}
                satirlar.append({"ortalama_sn": o, "esik": e, "ayrinti": r,
                                 **{g: float(np.mean(list(d.values()))) for g, d in r.items()}})
        uygun = [s for s in satirlar if s["yok"] <= a.hedef_far and (not a.izinli or s["drone"] > 0)]
        sec = max(uygun, key=lambda s: (round(s["drone"] + s.get("demo", 0), 4), -s["yok"], -s["ortalama_sn"])) if uygun else None
        if sec is None:
            print("Uygun kural bulunamadı. Otomatik seçim yapılmadı.")
        print(f"\n=== {yol.parent.name}/{yol.name} (adım {ck.get('adim')})")
        print(f"{'ort':>4}{'esik':>6}{'drone':>8}{'demo':>8}{'yanlis':>8}")
        for s in satirlar:
            if s is sec or (s["ortalama_sn"] in (3.0, 5.0) and round(s["esik"] * 100) % 10 == 0):
                demo = f"{100 * s['demo']:8.1f}" if "demo" in s else "       —"
                print(f"{s['ortalama_sn']:4.0f}{s['esik']:6.2f}{100 * s['drone']:8.1f}{demo}"
                      f"{100 * s['yok']:8.2f}{'  <== seçilen' if s is sec else ''}")
        for s in [x for x in satirlar if x is sec or (x["ortalama_sn"] == 3.0 and x["esik"] == 0.8)]:
            print(f"ayrıntı {s['ortalama_sn']:.0f} s / {s['esik']}:",
                  {g: {k: round(100 * v, 1) for k, v in d.items()} for g, d in s["ayrinti"].items()})
        cikti = VERI / "esik" / f"havuz_{yol.parent.name}_{yol.stem}.json"
        cikti.parent.mkdir(parents=True, exist_ok=True)
        cikti.write_text(json.dumps({"secilen": sec, "tum": satirlar, "veri_id": veri_id}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
