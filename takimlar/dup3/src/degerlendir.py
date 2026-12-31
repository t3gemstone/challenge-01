"""test-seti/ses/{normal,abnormal}/*.wav|csv -> sonuc.json (ana metrik AUC)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skorlayici import yukle              # noqa: E402
from ozellik import ses_yukle            # noqa: E402
from skor import auc, siniflandirma       # noqa: E402

KOK = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--model", default=str(KOK / "model"))
    ap.add_argument("--csv-sr", type=int, default=None)
    ap.add_argument("--saglayici", default="CPUExecutionProvider")
    a = ap.parse_args()

    kok = Path(a.test_seti) / "ses"
    dosyalar, etiket = [], []
    for ad, y in (("normal", 0), ("abnormal", 1)):
        for p in sorted((kok / ad).glob("*")):
            if p.suffix.lower() in (".wav", ".csv"):
                dosyalar.append(p); etiket.append(y)
    if len(set(etiket)) < 2:
        sys.exit(f"{kok}/normal ve {kok}/abnormal altında örnek bulunamadı")

    sk = yukle(a.model, a.saglayici)
    # ısınma
    sk.skor(ses_yukle(dosyalar[0], csv_sr=a.csv_sr))
    skorlar, sure = [], []
    for p in dosyalar:
        x = ses_yukle(p, csv_sr=a.csv_sr)
        t0 = time.perf_counter()
        skorlar.append(sk.skor(x))
        sure.append((time.perf_counter() - t0) * 1000)
    sure = np.array(sure)
    esik = sk.esik if sk.esik is not None else float(np.median(skorlar))
    sonuc = {
        "metrik_adi": "AUC",
        "metrik_degeri": round(auc(etiket, skorlar), 4),
        "fps": round(1000.0 / sure.mean(), 2),
        "gecikme_ort_ms": round(float(sure.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(sure, 95)), 2),
        "ornek_sayisi": len(dosyalar),
        "ek_metrikler": {k: round(v, 4) for k, v in siniflandirma(etiket, skorlar, esik).items()},
    }
    Path(a.sonuc).parent.mkdir(parents=True, exist_ok=True)
    Path(a.sonuc).write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
