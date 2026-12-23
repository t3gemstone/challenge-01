"""ONNX modelini kartın C7x/MMA hızlandırıcısı için TIDL ile derler (Docker içinde çalışır, bkz. derle.sh).

Adımlar:
  1. TIDLCompilationProvider ile derleme: kalibrasyon örnekleriyle 8-bit (ya da 16-bit) nicemleme yapılır,
     hızlandırıcıda çalışacak alt grafikler belirlenir ve artifacts/ klasörüne yazılır.
  2. Doğrulama: aynı örnekler TIDLExecutionProvider'ın PC emülasyonunda çalıştırılır ve nicemlenmemiş
     (float32, CPU) ONNX çıktısıyla karşılaştırılır. Kartta da aynı artifacts kullanılacağı için bu emülasyon
     kartın vereceği sonucu bit düzeyinde öngörür.
  3. Rapor: hangi düğümlerin hızlandırıcıya, hangilerinin CPU'ya gittiği yazdırılır (README için).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt


def oturum_ac(model, saglayici, secenekler):
    so = rt.SessionOptions()
    so.log_severity_level = 3
    return rt.InferenceSession(model, providers=[saglayici, "CPUExecutionProvider"],
                               provider_options=[secenekler, {}], sess_options=so)


def softmax_drone(logit):
    z = logit - logit.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kalibrasyon", required=True)
    ap.add_argument("--cikti", required=True, help="artifacts klasörü")
    ap.add_argument("--bit", type=int, default=8, choices=[8, 16])
    ap.add_argument("--kare", type=int, default=32, help="kalibrasyon örnek sayısı")
    ap.add_argument("--iterasyon", type=int, default=5)
    ap.add_argument("--ayar", default="{}", help="ek TIDL seçenekleri, JSON (ör. karışık hassasiyet listeleri)")
    ap.add_argument("--asama", choices=["derle", "dogrula"], required=True,
                    help="TIDL derleme ile emülasyonu aynı süreçte çalıştırınca çöküyor; ayrı süreçlerde çalıştırılır")
    a = ap.parse_args()

    kal = np.load(a.kalibrasyon).astype(np.float32)
    n = min(a.kare, len(kal))
    cikti = Path(a.cikti)
    secenekler = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(cikti),
        "platform": "J7",
        "version": "7.2",
        "tensor_bits": a.bit,
        "debug_level": 1,
        "max_num_subgraphs": 16,
        "deny_list": "",
        "accuracy_level": 1,
        "advanced_options:calibration_frames": n,
        "advanced_options:calibration_iterations": a.iterasyon,
        "advanced_options:add_data_convert_ops": 3,  # giriş/çıkış float dönüşümü hızlandırıcıda
    }
    secenekler.update(json.loads(a.ayar))
    giris = onnx.load(a.model).graph.input[0].name

    if a.asama == "derle":
        if cikti.exists():
            shutil.rmtree(cikti)
        cikti.mkdir(parents=True)
        print(f"== Derleme: {a.model}, {a.bit}-bit, {n} kalibrasyon örneği")
        s = oturum_ac(a.model, "TIDLCompilationProvider", secenekler)
        for i in range(n):
            s.run(None, {giris: kal[i:i + 1]})
        return

    print("== Doğrulama (PC emülasyonu vs float32 CPU)")
    cpu = rt.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    tidl = oturum_ac(a.model, "TIDLExecutionProvider", {k: secenekler[k] for k in
                                                        ("tidl_tools_path", "artifacts_folder")})
    ref = np.concatenate([cpu.run(None, {giris: kal[i:i + 1]})[0] for i in range(len(kal))])
    cik = np.concatenate([tidl.run(None, {giris: kal[i:i + 1]})[0] for i in range(len(kal))])
    p_ref, p_tidl = softmax_drone(ref), softmax_drone(cik)
    rapor = {
        "bit": a.bit,
        "ornek": int(len(kal)),
        "logit_max_fark": float(np.abs(ref - cik).max()),
        "olasilik_max_fark": float(np.abs(p_ref - p_tidl).max()),
        "olasilik_ort_fark": float(np.abs(p_ref - p_tidl).mean()),
        "karar_uyumu": float(((p_ref > 0.5) == (p_tidl > 0.5)).mean()),
    }

    # Hangi düğümler hızlandırıcıda? allowedNode.txt: [alt grafik sayısı, (düğüm sayısı, düğüm indeksleri...)...]
    g = onnx.load(a.model).graph
    tum = collections.Counter(nd.op_type for nd in g.node)
    sayilar = [int(t) for t in (cikti / "allowedNode.txt").read_text().split()]
    izinli, i = set(), 1
    for _ in range(sayilar[0]):
        k = sayilar[i]
        izinli.update(sayilar[i + 1:i + 1 + k])
        i += 1 + k
    hizlandirici = collections.Counter(g.node[j].op_type for j in izinli)
    rapor["dugum_sayisi"] = len(g.node)
    rapor["hizlandiricida"] = sum(hizlandirici.values())
    rapor["cpu_da"] = dict(tum - hizlandirici)
    rapor["op_dagilimi"] = dict(tum)
    rapor["alt_grafik_sayisi"] = len(list(cikti.glob("*_tidl_net.bin")))
    print(json.dumps(rapor, indent=2, ensure_ascii=False))
    (cikti / "derleme_raporu.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
