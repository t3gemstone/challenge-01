"""VisLoc çıkarım çekirdeği: aşağı bakan kamera karesinden uydu haritası eşleştirmesiyle konum (enlem, boylam).

PC'de ve T3-GEM-O1'de birebir aynı ön işleme ve arama kullanılır. Bu dosya yalnız numpy ve Pillow'a ihtiyaç duyar.
onnxruntime çağrıldığı anda içe aktarılır. Kartta TIDLExecutionProvider varsa o kullanılır, yoksa CPU'ya düşülür.

Ön işleme (eğitimle aynı, model/preprocess.json):
    RGB -> merkezden kare kırpma -> 256x256 -> /255 -> dairesel maske -> (x - mean) / std -> 1x3x256x256
Arama:
    sorgu 4 yönde (0/90/180/270°) gömülür; her harita karosu için en iyi yön alınır (kosinüs benzerliği);
    en iyi K karonun benzerlik ağırlıklı ortalaması konum tahminidir.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

MODEL_ADI = "gemstone_visloc_resnet18.onnx"
VARSAYILAN_ONISLEME = {
    "img_size": 256,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "circle_mask": True,
    "tta_rot90": 4,
    "gallery_scales_m": [400, 550, 700],
    "grid_step_m": 60.0,
}


# ----------------------------------------------------------------------------- yardımcılar
def haversine_m(lat1, lon1, lat2, lon2):
    """İki nokta (ya da dizi) arasındaki yer yüzeyi mesafesi, metre."""
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(np.asarray(lat2, dtype=np.float64) - np.asarray(lat1, dtype=np.float64))
    dl = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def onisleme_yukle(model_dizini: str | Path) -> dict:
    """model/preprocess.json varsa onu, yoksa varsayılanları döndürür."""
    cfg = dict(VARSAYILAN_ONISLEME)
    yol = Path(model_dizini) / "preprocess.json"
    if yol.is_file():
        cfg.update(json.loads(yol.read_text(encoding="utf-8")))
    return cfg


def kare_kirp(img: Image.Image) -> Image.Image:
    """Merkezden kare kırpma (esnetme yok)."""
    w, h = img.size
    s = min(w, h)
    x0, y0 = (w - s) // 2, (h - s) // 2
    return img.crop((x0, y0, x0 + s, y0 + s))


def _l2(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


# ----------------------------------------------------------------------------- ön işleme
class Onisleyici:
    def __init__(self, cfg: dict):
        self.boyut = int(cfg["img_size"])
        s = self.boyut
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        c = (s - 1) / 2.0
        if cfg.get("circle_mask", True):
            self.maske = (((yy - c) ** 2 + (xx - c) ** 2) <= (s / 2.0) ** 2).astype(np.float32)
        else:
            self.maske = np.ones((s, s), np.float32)
        self.mean = np.asarray(cfg["mean"], np.float32).reshape(3, 1, 1)
        self.std = np.asarray(cfg["std"], np.float32).reshape(3, 1, 1)

    def kare256(self, goruntu, kare: bool = True) -> np.ndarray:
        """PIL ya da RGB uint8 dizi -> (S, S, 3) uint8 (merkezden kare + yeniden boyut)."""
        img = goruntu if isinstance(goruntu, Image.Image) else Image.fromarray(np.asarray(goruntu, np.uint8))
        img = img.convert("RGB")
        if kare:
            img = kare_kirp(img)
        if img.size != (self.boyut, self.boyut):
            img = img.resize((self.boyut, self.boyut), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)

    def tensor(self, u8: np.ndarray) -> np.ndarray:
        """(S, S, 3) uint8 -> (1, 3, S, S) float32 normalize edilmiş, maskeli."""
        x = np.ascontiguousarray(u8, dtype=np.float32).transpose(2, 0, 1) / 255.0
        x = (x * self.maske - self.mean) / self.std
        return x[None].astype(np.float32)


# ----------------------------------------------------------------------------- ONNX oturumu
def oturum_olustur(model_dizini: str | Path, saglayici: str = "otomatik"):
    """(oturum, sağlayıcı_adı) döndürür. saglayici: 'otomatik' | 'tidl' | 'cpu'.

    TIDL için model/artifacts/ klasörü (x86'da edgeai-tidl-tools 11.00 ile derlenmiş) gerekir.
    """
    import onnxruntime as ort  # kartta TI'nin onnxruntime derlemesi

    model_dizini = Path(model_dizini)
    onnx_yolu = model_dizini / MODEL_ADI
    if not onnx_yolu.is_file():
        raise FileNotFoundError(f"Model bulunamadı: {onnx_yolu}")
    artifacts = model_dizini / "artifacts"
    mevcut = ort.get_available_providers()
    so = ort.SessionOptions()

    tidl_var = "TIDLExecutionProvider" in mevcut and artifacts.is_dir() and any(artifacts.iterdir())
    if saglayici == "tidl" and not tidl_var:
        raise RuntimeError(f"TIDL istendi ama kullanılamıyor (sağlayıcılar: {mevcut}, artifacts: {artifacts.is_dir()})")
    if saglayici in ("otomatik", "tidl") and tidl_var:
        secenek = {"artifacts_folder": str(artifacts), "debug_level": 0}
        sess = ort.InferenceSession(str(onnx_yolu), sess_options=so,
                                    providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                    provider_options=[secenek, {}])
        return sess, "TIDLExecutionProvider"

    tercih = ["CUDAExecutionProvider", "CPUExecutionProvider"] if saglayici == "otomatik" else ["CPUExecutionProvider"]
    prov = [p for p in tercih if p in mevcut] or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_yolu), sess_options=so, providers=prov)
    return sess, sess.get_providers()[0]


class Gomucu:
    """Görüntü -> L2 normlu gömme vektörü (embedding)."""

    def __init__(self, sess, cfg: dict):
        self.sess = sess
        self.on = Onisleyici(cfg)
        self.giris = sess.get_inputs()[0].name
        self.tta = int(cfg.get("tta_rot90", 4))

    def _calistir(self, x: np.ndarray) -> np.ndarray:
        return _l2(self.sess.run(None, {self.giris: x})[0].astype(np.float32))

    def gom_u8(self, u8: np.ndarray) -> np.ndarray:
        """Hazır (S, S, 3) uint8 kare -> (1, D)."""
        return self._calistir(self.on.tensor(u8))

    def sorgu(self, goruntu, kare: bool = True, tta: bool = True, yon_deg: float | None = None) -> np.ndarray:
        """Kamera karesi -> (k, D). tta=True: 4 yön (yön bilinmiyorsa).

        yon_deg verilirse (pusula/IMU, kuzeyden saat yönünde) kare kuzeye döndürülüp tek geçiş yapılır.
        """
        if yon_deg is not None:
            img = goruntu if isinstance(goruntu, Image.Image) else Image.fromarray(np.asarray(goruntu, np.uint8))
            # Karenin üstü yon_deg yönüne bakıyor; kuzeyi üste getirmek için saat yönünde yon_deg döndür
            # (PIL rotate pozitif açıda saat yönü TERSİNE döndürür, bu yüzden eksi).
            img = kare_kirp(img.convert("RGB")).rotate(-yon_deg, resample=Image.BILINEAR)
            return self.gom_u8(self.on.kare256(img, kare=False))
        u8 = self.on.kare256(goruntu, kare=kare)
        if not tta:
            return self.gom_u8(u8)
        return np.concatenate([self.gom_u8(np.ascontiguousarray(np.rot90(u8, k))) for k in range(self.tta)])


# ----------------------------------------------------------------------------- uydu haritası
class Harita:
    """Kuzey-yukarı uydu görüntüsü + köşe koordinatları (bounds: sol-üst enlem/boylam, sağ-alt enlem/boylam)."""

    def __init__(self, goruntu: Image.Image, bounds, mpp: float | None = None):
        self.img = goruntu.convert("RGB")
        self.W, self.H = self.img.size
        self.lt_lat, self.lt_lon, self.rb_lat, self.rb_lon = map(float, bounds)
        orta = 0.5 * (self.lt_lat + self.rb_lat)
        self.w_m = float(haversine_m(orta, self.lt_lon, orta, self.rb_lon))
        self.h_m = float(haversine_m(self.lt_lat, self.lt_lon, self.rb_lat, self.lt_lon))
        self.mpp_x, self.mpp_y = self.w_m / self.W, self.h_m / self.H
        if mpp is not None and abs(self.mpp_x - mpp) / mpp > 0.1:
            print(f"[UYARI] Harita çözünürlüğü json'daki {mpp} m/px ile uyuşmuyor ({self.mpp_x:.3f} m/px)")

    @classmethod
    def yukle(cls, goruntu_yolu: str | Path, meta_yolu: str | Path | None = None) -> "Harita":
        goruntu_yolu = Path(goruntu_yolu)
        meta_yolu = Path(meta_yolu) if meta_yolu else goruntu_yolu.with_suffix(".json")
        meta = json.loads(meta_yolu.read_text(encoding="utf-8"))
        return cls(Image.open(goruntu_yolu), meta["bounds"], meta.get("mpp"))

    def piksel(self, lat, lon):
        px = (lon - self.lt_lon) / (self.rb_lon - self.lt_lon) * self.W
        py = (lat - self.lt_lat) / (self.rb_lat - self.lt_lat) * self.H
        return px, py

    def konum(self, px, py):
        lon = self.lt_lon + px / self.W * (self.rb_lon - self.lt_lon)
        lat = self.lt_lat + py / self.H * (self.rb_lat - self.lt_lat)
        return lat, lon

    def kes(self, lat: float, lon: float, genislik_m: float, cikis: int = 256) -> np.ndarray | None:
        """(lat, lon) merkezli genislik_m metrelik kare karo -> (cikis, cikis, 3) uint8; dışarı taşarsa None."""
        px, py = self.piksel(lat, lon)
        yx, yy = 0.5 * genislik_m / self.mpp_x, 0.5 * genislik_m / self.mpp_y
        x0, y0, x1, y1 = (int(round(px - yx)), int(round(py - yy)), int(round(px + yx)), int(round(py + yy)))
        if x0 < 0 or y0 < 0 or x1 > self.W or y1 > self.H or (x1 - x0) < 16:
            return None
        parca = self.img.crop((x0, y0, x1, y1))
        yontem = Image.BOX if (x1 - x0) > cikis else Image.BILINEAR
        return np.asarray(parca.resize((cikis, cikis), yontem), dtype=np.uint8)

    def izgara(self, adim_m: float, kenar_m: float = 0.0):
        """Harita içinde adim_m aralıklı (lat, lon) noktaları; kenar_m kadar içeriden başlar."""
        xs = np.arange(kenar_m / self.mpp_x, self.W - kenar_m / self.mpp_x, adim_m / self.mpp_x)
        ys = np.arange(kenar_m / self.mpp_y, self.H - kenar_m / self.mpp_y, adim_m / self.mpp_y)
        gx, gy = np.meshgrid(xs, ys)
        lat, lon = self.konum(gx.ravel(), gy.ravel())
        return np.asarray(lat), np.asarray(lon)


def noktalari_oku(csv_yolu: str | Path):
    """enlem,boylam başlıklı CSV -> (lat dizisi, lon dizisi)."""
    lat, lon = [], []
    with open(csv_yolu, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lat.append(float(r["enlem"]))
            lon.append(float(r["boylam"]))
    return np.asarray(lat), np.asarray(lon)


# ----------------------------------------------------------------------------- harita veritabanı
class HaritaDB:
    """Uydu karolarının gömme vektörleri + merkez koordinatları. Kartta aynı (TIDL) modelle üretilmelidir."""

    def __init__(self, gomme, lat, lon, olcek=None):
        self.gomme = _l2(np.asarray(gomme, np.float32))
        self.lat = np.asarray(lat, np.float64)
        self.lon = np.asarray(lon, np.float64)
        self.olcek = np.asarray(olcek if olcek is not None else np.zeros(len(self.lat)), np.float32)

    def __len__(self):
        return len(self.lat)

    def kaydet(self, yol: str | Path, **ek):
        np.savez_compressed(yol, embeddings=self.gomme.astype(np.float16), lats=self.lat, lons=self.lon,
                            scales=self.olcek, **ek)

    @classmethod
    def yukle(cls, yol: str | Path) -> "HaritaDB":
        d = np.load(yol)
        return cls(d["embeddings"], d["lats"], d["lons"], d["scales"] if "scales" in d.files else None)

    @classmethod
    def olustur(cls, gomucu: Gomucu, harita: Harita, lat, lon, olcekler, ilerleme: bool = True) -> "HaritaDB":
        gomme, la, lo, ol = [], [], [], []
        n, t0 = len(lat), time.time()
        for i, (a, b) in enumerate(zip(lat, lon)):
            for s in olcekler:
                karo = harita.kes(float(a), float(b), float(s), gomucu.on.boyut)
                if karo is None:
                    continue
                gomme.append(gomucu.gom_u8(karo)[0])
                la.append(a)
                lo.append(b)
                ol.append(s)
            if ilerleme and (i + 1) % 500 == 0:
                print(f"  [DB] {i + 1}/{n} nokta, {len(gomme)} karo, {time.time() - t0:.0f} sn", flush=True)
        if not gomme:
            raise RuntimeError("Haritadan hiç karo kesilemedi (koordinatları/ölçekleri kontrol edin).")
        return cls(np.stack(gomme), la, lo, ol)

    def ara(self, sorgu: np.ndarray, top_k: int = 3, son_konum=None, yaricap_m: float | None = None,
            esik: float = 0.35, komsu_m: float = 120.0) -> dict:
        """sorgu: (k, D) -> {'lat','lon','top1_lat','top1_lon','benzerlik','mod','top5'}

        Konum = en iyi karo ve ona komsu_m içindeki en iyi (top_k-1) karonun benzerlik ağırlıklı ortalaması.
        (Uzak karolar ortalamaya girmez; aksi halde benzerlikler yakınsa tahmin iki aday arasına kayar.)
        """
        sims = (self.gomme @ np.asarray(sorgu, np.float32).T).max(axis=1)   # her karo için en iyi yön
        aday = None
        mod = "KURESEL"
        if son_konum is not None and yaricap_m:
            m = haversine_m(son_konum[0], son_konum[1], self.lat, self.lon) <= yaricap_m
            if m.any() and sims[m].max() >= esik:
                aday = np.nonzero(m)[0]
                mod = f"YEREL {yaricap_m:.0f} m"
            else:
                mod = "KURESEL (yeniden kilit)"
        idx_havuz = aday if aday is not None else np.arange(len(sims))
        s_havuz = sims[idx_havuz]
        sirali = idx_havuz[np.argsort(-s_havuz)]
        en_iyi = sirali[0]
        yakin = haversine_m(self.lat[en_iyi], self.lon[en_iyi], self.lat[sirali], self.lon[sirali]) <= komsu_m
        ust = sirali[yakin][:top_k]
        w = np.exp((sims[ust] - sims[ust[0]]) * 10.0)
        w /= w.sum()
        return {
            "lat": float((w * self.lat[ust]).sum()), "lon": float((w * self.lon[ust]).sum()),
            "top1_lat": float(self.lat[ust[0]]), "top1_lon": float(self.lon[ust[0]]),
            "benzerlik": float(sims[ust[0]]), "mod": mod, "top5": sirali[:5],
        }
