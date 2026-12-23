"""Mikrofon veya O1 gerektirmeyen canlı akış ve rapor testleri."""
import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from akis import Akis, sinyal_olc
from arayuz import Arayuz, zaman_cizgisi
from cikarim import KararVerici, klip_alarmi, sinirli_kazanc
from rapor import olustur


class CanliTesti(unittest.TestCase):
    def test_sinyal(self):
        for genlik, durum in [(0, "sifir"), (0.001, "dusuk"), (0.2, "normal"), (1, "kirpilma")]:
            x = np.full(8000, genlik, dtype=np.float32)
            db, ad = sinyal_olc(x)
            self.assertTrue(np.isfinite(db))
            self.assertEqual(ad, durum)
            self.assertLessEqual(float(sinirli_kazanc(x).max()), min(1, 10 * genlik) + 1e-6)
            if genlik >= 0.2:
                np.testing.assert_array_equal(x, sinirli_kazanc(x))

    def test_olay(self):
        a = Akis()
        a.ekle(False, 1, "normal", True)
        for alarm in [False, True, True, False, True, False]:
            a.ekle(alarm, 10, "normal")
        self.assertEqual(a.rapor()["son_baslangiclar_sn"], [3., 1.5])
        self.assertEqual(a.rapor()["alarm_araliklari_sn"], [(1.5, 2.5), (3., 3.5)])
        self.assertEqual(a.rapor()["alarm_suresi_sn"], 1.5)
        self.assertIsNone(a.rapor()["yanlis_alarm_saat"])
        self.assertEqual(a.rapor(True)["yanlis_alarm_saat"], 2400)
        a.tasma = 1
        self.assertIsNone(a.rapor(True)["yanlis_alarm_saat"])
        a.tasma = 0
        a.ekle(False, 501, "sifir")
        self.assertIsNone(a.rapor(True)["yanlis_alarm_saat"])
        self.assertEqual(a.rapor()["butce_asimi"], 1)

    def test_zaman_cizgisi(self):
        a = Akis()
        for i in range(1, 141):
            a.ekle(44 <= i < 101, 30, "normal")
            if i == 44:
                self.assertEqual(a.araliklar, [(22., None)])
                grafik, _ = zaman_cizgisi(a, 140, 70)
                self.assertIn("█", grafik)
                self.assertIn("┄", grafik)
        self.assertEqual(a.araliklar, [(22., 50.5)])
        grafik, eksen = zaman_cizgisi(a, 140, 70)
        self.assertEqual(re.sub(r"\x1b\[[0-9;]*m", "", grafik), "━"*44 + "█"*57 + "━"*39)
        self.assertTrue(eksen.endswith("70 sn"))
        self.assertIn("█", zaman_cizgisi(a, 40)[0])

    def test_acik_alarm(self):
        a = Akis()
        a.ekle(True, 30, "normal")
        with redirect_stdout(io.StringIO()) as out:
            ui = Arayuz("CPU", "dosya prova.wav", .85, 2, 70)
            ui.ekle(np.zeros((128, 51)), .99, .98, 30, -28, "normal", a, 0, False)
            ui.kapat()
        self.assertIn("0,5–şimdi", out.getvalue())
        self.assertIn("0,5–kayıt sonu", out.getvalue())
        self.assertIn("ANALİZ TAMAMLANDI", out.getvalue())
        self.assertIsNone(a.rapor()["alarm_araliklari_sn"][0][1])

    def test_karar(self):
        for ol in ([1.] * 3, [.85] * 4, [1.] * 4, [0.] * 3 + [1.] * 5):
            karar = KararVerici()
            canli = [karar.ekle(p)[1] for p in ol]
            self.assertEqual(klip_alarmi(ol), (any(canli), (canli.index(True)+1)/2 if any(canli) else None))

    def test_panel(self):
        a = Akis()
        with redirect_stdout(io.StringIO()):
            ui = Arayuz("TIDL (C7x/MMA)", "mikrofon (arecord plughw:1,0)", .85, 2)
        for w, h in [(40, 12), (80, 24), (130, 42)]:
            for kalan, mesaj in [(1.5, "ANALİZ EDİLİYOR"), (0, "DRONE ALGILANDI")]:
                a.ekle(not kalan, 31, "normal")
                out = io.StringIO()
                with patch("arayuz.shutil.get_terminal_size", return_value=os.terminal_size((w, h))), redirect_stdout(out):
                    ui.ekle(np.ones((128, 51)), .93, .92, 31, -24, "normal", a, kalan, False)
                satirlar = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", out.getvalue()).splitlines()
                self.assertLessEqual(max(map(len, satirlar)), w - 1)
                self.assertLess(len(satirlar), h)
                self.assertIn(mesaj, out.getvalue())

    def test_prova(self):
        wav = sorted((KOK / "test-seti/ornekler/drone").glob("*.wav"))[0]
        with tempfile.TemporaryDirectory() as d:
            c, j, h = [Path(d) / f"rapor.{uz}" for uz in ("csv", "json", "html")]
            subprocess.run([sys.executable, "-B", "-X", "utf8", str(KOK / "src/dinle.py"),
                            "--cpu", "--hizli", "--wav", str(wav), "--arayuz", "--kayit", str(c),
                            "--rapor", str(j)], stdout=subprocess.DEVNULL, check=True)
            bilgi = json.loads(j.read_text(encoding="utf-8"))
            with c.open(encoding="utf-8") as f:
                satir = list(csv.DictReader(f))
            self.assertEqual(len(satir), 20)
            self.assertEqual([r["hazir"] for r in satir[:4]], ["0", "0", "0", "1"])
            self.assertIsNone(bilgi["yanlis_alarm_saat"])
            self.assertFalse(bilgi["dusuk_seviye"])
            olustur(c, j, h)
            html = h.read_text(encoding="utf-8")
            self.assertNotIn(wav.name, html)
            self.assertNotIn("__OTURUM__", html)
            bilgi["oturum"] = "farkli"
            j.write_text(json.dumps(bilgi), encoding="utf-8")
            with self.assertRaises(ValueError):
                olustur(c, j, h)


if __name__ == "__main__":
    unittest.main()
