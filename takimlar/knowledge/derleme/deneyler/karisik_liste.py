"""Karışık hassasiyet listeleri: hangi katman çıktıları 16 bit kalır (TIDL output_feature_16bit_names_list
ve params_16bit_names_list). Taban 8 bittir; listede olmayan katmanlar 8 bit çalışır.
  python3 karisik_liste.py model.onnx se     > D5_ayar.json   SE blokları, ilk ve son katmanlar 16 bit
  python3 karisik_liste.py model.onnx dw     > D6a_ayar.json  6 pahalı depthwise blok 8 bit, gerisi 16 bit
  python3 karisik_liste.py model.onnx dwgen  > D6b_ayar.json  aynı bloklarda genişletme evrişimi de 8 bit
Pahalı bloklar kartta debug_level 1 katman profilinden seçildi (features.4-6 ve 13-15, docs/hizlandirici.md)."""
import json
import re
import sys

import onnx

model, tur = sys.argv[1:3]
dugum = [(n.op_type, n.name, n.output[0]) for n in onnx.load(model).graph.node]
if tur == "se":
    onalti = [c for i, (op, ad, c) in enumerate(dugum)
              if i <= 2 or i >= len(dugum) - 9
              or re.search(r"/block\.2/(c1|c2|Sigmoid|Mul|GlobalAveragePool|Relu)", ad)]
    params = [c for op, ad, c in dugum if op == "Conv" and c in onalti]
else:
    bloklar = r"block\.1" if tur == "dw" else r"block\.[01]"
    sekiz = {c for op, ad, c in dugum if re.search(r"/features\.(4|5|6|13|14|15)/block/%s/" % bloklar, ad)}
    onalti = params = [c for op, ad, c in dugum if c not in sekiz]
json.dump({"advanced_options:output_feature_16bit_names_list": ",".join(onalti),
           "advanced_options:params_16bit_names_list": ",".join(params)}, sys.stdout)
