"""Geçici WAV'larla paket ve isteğe bağlı CPU eğitim denemesi. Gerçek veri kullanmaz."""
import argparse
import csv
import os
import runpy
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np


def dene(kok, egitim):
    os.environ["VERI_DIZINI"] = str(kok)
    os.environ["OTURUM_DOSYASI"] = str(Path(__file__).with_name("oturumlar.csv"))
    import izinli

    assert izinli.fs_uygun("CC0-1.0") and izinli.fs_uygun("CC-BY-4.0")
    for ad in ("CC-BY-NC-3.0", "CC-BY-SA-4.0", "Sampling+", "", "CC-BY-ND-4.0"):
        assert not izinli.fs_uygun(ad)
    rng = np.random.default_rng(3)
    for ad in ("drone", "ortam"):
        d = kok / "kayitlar" / ad
        d.mkdir(parents=True)
        for bolum in ("e", "k", "t"):
            with wave.open(str(d / f"{ad}_itu-{bolum}_20261217_010101.wav"), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                w.writeframes(rng.integers(-5000, 5000, 160000, dtype=np.int16).tobytes())
    hedef = kok / "izinli"
    liste = kok / "aday.csv"
    izinli.listele(liste)
    with liste.open(encoding="utf-8") as f:
        aday = list(csv.DictReader(f))
    assert len(aday) == 4 and all(r["kullanim"] != "test" for r in aday)

    def yaz(satirlar):
        with liste.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=izinli.ALANLAR)
            w.writeheader()
            w.writerows(satirlar)

    def reddet(islem):
        try:
            islem()
        except SystemExit:
            return
        raise AssertionError("Geçersiz girdi kabul edildi")

    reddet(lambda: izinli.hazirla(liste, hedef))
    onay = [dict(r, kanit="sentetik", onay="evet") for r in aday]
    yaz([dict(onay[0], kullanim="test")] + onay[1:])
    reddet(lambda: izinli.hazirla(liste, kok / "yanlis"))
    yaz(onay)
    izinli.hazirla(liste, hedef)
    x, kal, poz, _, _, kimlik = izinli.yukle(hedef)
    assert len(x) == 80 and kal.sum() == poz.sum() == 40
    del x
    derleme = Path(__file__).resolve().parents[1] / "derleme" / "kalibrasyon_hazirla.py"
    sys.argv = [str(derleme), "--izinli", str(hedef), "--n", "8"]
    runpy.run_path(str(derleme), run_name="__main__")
    assert np.load(kok / "tidl/kalibrasyon.npy").shape == (8, 1, 128, 51)
    import test_seti_olustur
    import yayin_paketi
    fs = kok / "freesound" / "ucak"
    fs.mkdir(parents=True)
    (fs / "liste.csv").write_text("id,yazar,lisans,durum,adres\n12,örnek,CC-BY-4.0,tamam,https://freesound.org/s/12/\n",
                                  encoding="utf-8")
    d = kok / "kayitlar" / "ucak"
    d.mkdir()
    ses = rng.integers(-20000, 20000, 160000, dtype=np.int16)
    for yol in [fs / "12.wav", d / "ucak_fs-ucak_20260101_001000.wav"]:
        with wave.open(str(yol), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            w.writeframes(ses.tobytes())
        ses = np.round(ses.astype(np.float32) / 32768 * 32767).astype(np.int16)
    aday_dizin, inceleme, yayin = kok / "aday", kok / "inceleme.csv", kok / "yayin"
    sys.argv = ["test_seti_olustur", "--hedef", str(aday_dizin), "--inceleme", str(inceleme), "--yaz"]
    test_seti_olustur.main()
    reddet(lambda: yayin_paketi.yayinla(aday_dizin, inceleme, yayin))
    rows = yayin_paketi.oku(inceleme)
    for r in rows:
        r.update(dinlendi="evet", kanit="sentetik", karar="ret" if r["alt_tur"] == "ortam" else "kabul")
    karar = kok / "karar.csv"
    yayin_paketi.yaz(karar, rows)
    yayin_paketi.yayinla(aday_dizin, karar, yayin)
    assert yayin_paketi.oku(yayin / "docs/freesound_atif.csv")[0]["id"] == "12"
    assert len(yayin_paketi.oku(yayin / "test-seti/bilgi.csv")) == 2
    if egitim:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        import egit
        import esik_havuz
        torch.set_num_threads(2)
        torch.manual_seed(7)
        (kok / "agirliklar").mkdir()
        genislik, dosya = egit.MODELLER["mn10"]
        m = egit.get_model(num_classes=527, pretrained_name=None, width_mult=genislik)
        torch.save(m.state_dict(), kok / "agirliklar" / dosya)
        sys.argv = ["egit", "--izinli", str(hedef), "--model", "mn10", "--ad", "deneme",
                    "--adim", "1", "--batch", "4"]
        egit.main()
        ck = kok / "egitim/deneme/en_iyi.pt"
        assert torch.load(ck, weights_only=True)["veri_id"] == kimlik
        sys.argv = ["esik", str(ck), "--izinli", str(hedef)]
        esik_havuz.main()
        eski = kok / "eski.pt"
        torch.save({"model_adi": "mn10"}, eski)
        sys.argv = ["egit", "--izinli", str(hedef), "--model", "mn10", "--ad", "eski",
                    "--ogretmen", str(eski), "--adim", "1", "--batch", "4"]
        reddet(egit.main)
    with (hedef / "ses.pcm").open("ab") as f:
        f.write(b"x")
    reddet(lambda: izinli.yukle(hedef))
    print("Geçici paket denemesi başarılı")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--egitim", action="store_true")
    with tempfile.TemporaryDirectory() as dizin:
        dene(Path(dizin), ap.parse_args().egitim)
