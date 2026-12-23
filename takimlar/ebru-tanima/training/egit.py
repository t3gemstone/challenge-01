"""
Ebru türü sınıflandırıcı: MobileNetV2 ile transfer öğrenme (transfer learning).

Kullanım:
    python egit.py --veri ebru_veri_klasoru --cikti cikti_klasoru

Adımlar:
 1. Görselleri oku, aynı kaynaktan gelenleri (aynı kitap, kırpım) gruplara ayır.
 2. Grupları bölmeden eğitim / doğrulama / test (train / val / test) ayır.
 3. Aşama 1: Önceden eğitilmiş MobileNetV2 gövdesini dondur (freeze),
    yalnızca son sınıflandırma katmanını eğit.
 4. Aşama 2: Gövdenin üst katmanlarını çok küçük öğrenme hızıyla ince ayar (fine-tune).
 5. Testte doğruluk (accuracy) + karışıklık matrisi (confusion matrix) üret.
 6. Modeli ONNX'e aktar (kartta onnxruntime + TIDL ile çalışacak biçim).
"""
import argparse, os, re, json, random
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--veri", required=True)
ap.add_argument("--cikti", default="cikti")
ap.add_argument("--siniflar", default="battal,bulbul_yuvasi,cicekli,sal,tarak")
ap.add_argument("--epok1", type=int, default=20)
ap.add_argument("--epok2", type=int, default=15)
ap.add_argument("--tohum", type=int, default=42)
a = ap.parse_args()

import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, classification_report

random.seed(a.tohum); np.random.seed(a.tohum); tf.random.set_seed(a.tohum)
os.makedirs(a.cikti, exist_ok=True)
SINIFLAR = a.siniflar.split(",")
BOYUT = 224          # MobileNetV2'nin beklediği giriş boyutu
YUKLEME = 256        # biraz büyük yükle, eğitimde rastgele 224'lük parça kes

# ---------- 1. Veri ve gruplar ----------
def grup_anahtari(dosya):
    """Aynı kaynağın kopyalarını aynı gruba koy:
    parantez içini (cropped, page 3, 01 of 14...) at, harf/rakam dışını sil, ilk 40 karakter."""
    ad = os.path.splitext(dosya)[0].lower()
    ad = re.sub(r"\(.*?\)", "", ad)
    ad = re.sub(r"[^a-z0-9]", "", ad)
    return ad[:40]

yollar, etiketler, gruplar = [], [], []
for i, s in enumerate(SINIFLAR):
    for f in sorted(os.listdir(os.path.join(a.veri, s))):
        yollar.append(os.path.join(a.veri, s, f)); etiketler.append(i); gruplar.append(grup_anahtari(f))
etiketler = np.array(etiketler)
print("Görsel sayıları:", {s: int((etiketler == i).sum()) for i, s in enumerate(SINIFLAR)})
print("Farklı kaynak grubu:", len(set(gruplar)))

def yukle(p):
    im = Image.open(p).convert("RGB").resize((YUKLEME, YUKLEME))
    return np.asarray(im, dtype=np.uint8)
X = np.stack([yukle(p) for p in yollar])

# ---------- 2. Gruba duyarlı bölme ----------
# 7 parçaya böl: 1 parça test (~%15), 1 parça doğrulama (~%15), 5 parça eğitim (~%70)
sgk = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=a.tohum)
parcalar = [te for _, te in sgk.split(X, etiketler, gruplar)]
test_i, val_i = parcalar[0], parcalar[1]
egitim_i = np.concatenate(parcalar[2:])
for ad, ix in [("eğitim", egitim_i), ("doğrulama", val_i), ("test", test_i)]:
    print(f"{ad}: {len(ix)} ->", np.bincount(etiketler[ix], minlength=len(SINIFLAR)).tolist())
assert not (set(np.array(gruplar)[test_i]) & set(np.array(gruplar)[egitim_i])), "sızıntı!"
with open(os.path.join(a.cikti, "bolme.json"), "w", encoding="utf-8") as f:
    json.dump({"egitim": [yollar[i] for i in egitim_i], "dogrulama": [yollar[i] for i in val_i],
               "test": [yollar[i] for i in test_i]}, f, ensure_ascii=False, indent=1)

# ---------- Sınıf ağırlıkları (class weights) ----------
say = np.bincount(etiketler[egitim_i], minlength=len(SINIFLAR))
agirlik = {i: float(len(egitim_i) / (len(SINIFLAR) * say[i])) for i in range(len(SINIFLAR))}
print("Sınıf ağırlıkları:", {SINIFLAR[i]: round(w, 2) for i, w in agirlik.items()})

# ---------- Veri çoğaltma (data augmentation) ----------
# Kamera kağıdın bir kısmını, farklı ışıkta, farklı açıda görecek: bunları taklit ediyoruz.
cogalt = tf.keras.Sequential([
    tf.keras.layers.RandomCrop(BOYUT, BOYUT),
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom((-0.1, 0.3)),
    tf.keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
    tf.keras.layers.RandomContrast(0.2),
])
merkez = tf.keras.layers.CenterCrop(BOYUT, BOYUT)

def ds(ix, egitim):
    d = tf.data.Dataset.from_tensor_slices((X[ix], etiketler[ix]))
    if egitim: d = d.shuffle(len(ix), seed=a.tohum)
    d = d.batch(32)
    if egitim: d = d.map(lambda x, y: (cogalt(tf.cast(x, tf.float32), training=True), y))
    else:      d = d.map(lambda x, y: (merkez(tf.cast(x, tf.float32)), y))
    return d.prefetch(2)
ds_egitim, ds_val, ds_test = ds(egitim_i, True), ds(val_i, False), ds(test_i, False)

# ---------- 3. Model ----------
# Giriş: 0-255 aralığında RGB (kart kameradan geleni doğrudan verebilsin).
# Ölçekleme (-1..1) modelin içinde.
govde = tf.keras.applications.MobileNetV2(input_shape=(BOYUT, BOYUT, 3), include_top=False,
                                          weights="imagenet", pooling="avg")
govde.trainable = False   # dondur
giris = tf.keras.Input((BOYUT, BOYUT, 3), name="goruntu")
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(giris)
x = govde(x, training=False)
x = tf.keras.layers.Dropout(0.3)(x)   # aşırı öğrenmeye (overfitting) karşı
cikis = tf.keras.layers.Dense(len(SINIFLAR), activation="softmax", name="olasilik")(x)
model = tf.keras.Model(giris, cikis)

dur = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
print("\n=== Aşama 1: yalnızca son katman ===")
g1 = model.fit(ds_egitim, validation_data=ds_val, epochs=a.epok1, class_weight=agirlik, callbacks=[dur], verbose=2)

# ---------- 4. İnce ayar (fine-tuning) ----------
govde.trainable = True
for k in govde.layers[:-30]:   # yalnızca son 30 katmanı aç
    k.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
print("\n=== Aşama 2: ince ayar ===")
g2 = model.fit(ds_egitim, validation_data=ds_val, epochs=a.epok2, class_weight=agirlik, callbacks=[dur], verbose=2)

# ---------- 5. Test ----------
olas = model.predict(ds_test, verbose=0)
tahmin = olas.argmax(1); gercek = etiketler[test_i]
dogruluk = float((tahmin == gercek).mean())
cm = confusion_matrix(gercek, tahmin, labels=range(len(SINIFLAR)))
rapor = classification_report(gercek, tahmin, labels=range(len(SINIFLAR)), target_names=SINIFLAR, zero_division=0)
print(f"\nTEST DOĞRULUĞU: {dogruluk:.3f}\n{rapor}\nKarışıklık matrisi (satır=gerçek, sütun=tahmin):\n{cm}")
with open(os.path.join(a.cikti, "rapor.txt"), "w", encoding="utf-8") as f:
    f.write(f"Test doğruluğu: {dogruluk:.4f}  (test görsel sayısı: {len(test_i)})\n\n{rapor}\n"
            f"Sınıflar: {SINIFLAR}\nKarışıklık matrisi (satır=gerçek, sütun=tahmin):\n{cm}\n")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(SINIFLAR)), SINIFLAR, rotation=45, ha="right"); ax.set_yticks(range(len(SINIFLAR)), SINIFLAR)
for i in range(len(SINIFLAR)):
    for j in range(len(SINIFLAR)):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(f"Test karışıklık matrisi (doğruluk {dogruluk:.0%})")
fig.tight_layout(); fig.savefig(os.path.join(a.cikti, "karisiklik_matrisi.png"), dpi=120)

# ---------- 6. Kaydet ve ONNX'e aktar ----------
model.save(os.path.join(a.cikti, "ebru_mobilenetv2.keras"))
with open(os.path.join(a.cikti, "siniflar.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(SINIFLAR) + "\n")
import tf2onnx, onnxruntime as ort
spec = (tf.TensorSpec((1, BOYUT, BOYUT, 3), tf.float32, name="goruntu"),)
onnx_yol = os.path.join(a.cikti, "ebru_mobilenetv2.onnx")
tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=onnx_yol)
# Kontrol: ONNX ile Keras aynı sonucu veriyor mu?
oturum = ort.InferenceSession(onnx_yol, providers=["CPUExecutionProvider"])
gir = oturum.get_inputs()[0].name
ornek = merkez(tf.cast(X[test_i[:8]], tf.float32)).numpy()
o = np.concatenate([oturum.run(None, {gir: ornek[i:i + 1]})[0] for i in range(len(ornek))])
print("ONNX-Keras en büyük fark:", float(np.abs(o - model.predict(ornek, verbose=0)).max()))
print("Bitti. Çıktılar:", a.cikti)
