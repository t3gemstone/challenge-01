"""Hızlandırıcı (TIDL, C7x/MMA) ile CPU karşılaştırması: gecikme, CPU payı, çıktı uyumu. README tablosu buradan.

Ölçülenler (her biri --tekrar kez, ilk 10 çağrı ısınma):
  * log-mel (numpy, CPU)                                    -> her iki durumda da CPU'da
  * model: TIDL (varsa) ve CPU (onnxruntime, 1 / 2 / 4 iş parçacığı)
  * CPU zamanı: süreç CPU süresi / pencere. 0,5 s'lik pencere başına gereken CPU payı = cpu_ms / 500 ms
  * Uyum: TIDL ile CPU (float32) olasılıkları arasındaki fark, aynı girdilerde

Kartta: sudo bash -c 'source /opt/t3-edgeai-env && python3 src/hiz_olcum.py'
Birden çok model (ör. mn05 / mn10 / mn40 boyut karşılaştırması; her modelin kendi artifacts klasörü):
        python3 src/hiz_olcum.py --model model/drone_mn05.onnx model/aday_mn40.onnx \
                                 --artifacts model/artifacts model/artifacts_mn40
Çıktı : ekrana markdown tablo + --json dosyası
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ozellik  # noqa: E402
from cikarim import VARSAYILAN_ARTIFACTS, VARSAYILAN_MODEL  # noqa: E402


def olc(fn, girdiler, tekrar):
    for x in girdiler[:10]:
        fn(x)
    duvar, cpu = [], []
    for i in range(tekrar):
        x = girdiler[i % len(girdiler)]
        t, c = time.perf_counter(), time.process_time()
        fn(x)
        duvar.append((time.perf_counter() - t) * 1000)
        cpu.append((time.process_time() - c) * 1000)
    d = np.array(duvar)
    return {"ort_ms": float(d.mean()), "p50_ms": float(np.median(d)), "p95_ms": float(np.percentile(d, 95)),
            "cpu_ms": float(np.mean(cpu))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekrar", type=int, default=300)
    ap.add_argument("--model", type=Path, nargs="+", default=[VARSAYILAN_MODEL])
    ap.add_argument("--artifacts", type=Path, nargs="+", default=None)
    ap.add_argument("--cpu-is-parcaciklari", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--json", type=Path, default=Path("hiz_olcum.json"))
    a = ap.parse_args()
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    # gerçekçi aralıkta rastgele sesler (beyaz/renkli gürültü + harmonik), uyum ölçümü için
    t = np.arange(ozellik.PENCERE_ORNEK) / ozellik.ORNEKLEME_HIZI
    sesler = []
    for i in range(64):
        f0 = rng.uniform(80, 400)
        harm = sum(np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6)) / h for h in range(1, 12))
        x = rng.uniform(0, 1) * harm + rng.uniform(0.05, 1) * rng.standard_normal(len(t))
        sesler.append((x / np.abs(x).max() * rng.uniform(0.01, 0.5)).astype(np.float32))
    mels = [ozellik.log_mel(x)[None, None] for x in sesler]

    sonuc = {"makine": platform.machine(), "cekirdek": os.cpu_count(),
             "saglayicilar": ort.get_available_providers()}
    sonuc["log_mel"] = olc(ozellik.log_mel, sesler, a.tekrar)

    def olasilik(oturum, m):
        lo = oturum.run(None, {"mel": m})[0][0].astype(np.float64)
        e = np.exp(lo - lo.max())
        return e[1] / e.sum()

    tidl_var = "TIDLExecutionProvider" in ort.get_available_providers()
    if not tidl_var:
        print("TIDL bulunamadı: yalnızca CPU ölçülüyor", flush=True)
    if a.artifacts and len(a.artifacts) != len(a.model):
        ap.error("Her ONNX için kendi --artifacts dizini gerekli")
    artifacts = a.artifacts or [VARSAYILAN_ARTIFACTS if p.resolve() == VARSAYILAN_MODEL.resolve()
                                else None for p in a.model]
    sonuc["model"] = {}
    for model_yolu, art in zip(a.model, artifacts):
        oturumlar = {}
        for n in a.cpu_is_parcaciklari:
            so = ort.SessionOptions()
            so.intra_op_num_threads = n
            oturumlar[f"CPU ({n} iş parçacığı)"] = ort.InferenceSession(str(model_yolu), so,
                                                                          providers=["CPUExecutionProvider"])
        if tidl_var and art is not None and Path(art).is_dir():
            oturumlar["TIDL (C7x/MMA)"] = ort.InferenceSession(
                str(model_yolu), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": str(art)}, {}])
            if "TIDLExecutionProvider" not in oturumlar["TIDL (C7x/MMA)"].get_providers():
                raise SystemExit("TIDL oturumu CPU'ya döndü, hızlandırma ölçümü durduruldu")
        elif tidl_var:
            print(f"{model_yolu.name}: artifacts ({art}) yok, TIDL ölçülmüyor", flush=True)
        referans = [olasilik(next(iter(oturumlar.values())), m) for m in mels]
        for ad, oturum in oturumlar.items():
            r = olc(lambda m, o=oturum: o.run(None, {"mel": m}), mels, a.tekrar)
            p = np.array([olasilik(oturum, m) for m in mels])
            r["olasilik_farki_en_buyuk"] = float(np.abs(p - referans).max())
            r["karar_uyumu_0_5"] = float(np.mean((p > 0.5) == (np.array(referans) > 0.5)))
            sonuc["model"][f"{model_yolu.stem} · {ad}"] = r
            print(f"  {model_yolu.stem} · {ad}: {r['ort_ms']:.2f} ms", flush=True)

    lm = sonuc["log_mel"]
    print(f"\nMakine: {sonuc['makine']}, {sonuc['cekirdek']} çekirdek | sağlayıcılar: {', '.join(sonuc['saglayicilar'])}")
    print(f"log-mel (numpy, CPU): ort {lm['ort_ms']:.2f} ms, p95 {lm['p95_ms']:.2f} ms\n")
    print("| Model nerede | Model ort / p95 (ms) | Pencere başına toplam (ms) | Pencere başına CPU zamanı (ms) "
          "| Gerçek zamanda CPU payı | float32 CPU'dan en büyük olasılık farkı |")
    print("|---|---|---|---|---|---|")
    for ad, r in sonuc["model"].items():
        toplam = lm["ort_ms"] + r["ort_ms"]
        cpu = lm["cpu_ms"] + r["cpu_ms"]
        r["toplam_ms"], r["toplam_cpu_ms"], r["cpu_payi"] = toplam, cpu, cpu / 500.0
        print(f"| {ad} | {r['ort_ms']:.2f} / {r['p95_ms']:.2f} | {toplam:.2f} | {cpu:.2f} | %{100 * cpu / 500:.1f} "
              f"| {r['olasilik_farki_en_buyuk']:.4f} |")
    a.json.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nKaydedildi: {a.json}")


if __name__ == "__main__":
    main()
