"""gemstone_visloc_colab_v2.ipynb üretici. Kullanım: python make_nb_v2.py <çıktı.ipynb>"""
import ast
import json
import sys

cells = []


def md(src):
    cells.append(("markdown", src.strip("\n")))


def code(src):
    cells.append(("code", src.strip("\n")))


md(r"""
# T3 Gemstone Challenge (Edge AI) — Kamera Görüntüsü ile GPS Tahmini (VisLoc) — **v2**
**Hedef donanım:** T3-GEM-O1 (TI AM67A, TIDL, SDK 11.00) · **Kamera:** aşağı bakan (nadir)

### v1'e göre neler değişti? (teşhis: v1 eğitimde R@1 %49, doğrulamada rastgele seviyede kaldı)
| Sorun (v1) | v2 çözümü |
|---|---|
| Uydu karosu sabit 250 m, drone karesi yerde ≥500 m görüyor (ölçek uyuşmazlığı) | **Bölgeye özel ölçek kalibrasyonu** (eğitim bölgelerinde otomatik), doğrulama/test'te **çok ölçekli galeri** |
| Dikdörtgen drone karesi 256×256'ya **esnetiliyordu** | **Merkezden kare kırpma** |
| Yön (yaw) güvenilmez, 360° serbest döndürme çok zor | 90° adım + ±15° artırım, **dairesel maske** (döndürmede köşe artefaktı yok), çıkarımda **4 yönlü TTA** |
| Su/düz tarla gibi özelliksiz kareler | **Doku skoru ile ayıklama** (yalnız eğitimde) |
| Aşırı öğrenme | conv1+layer1+layer2 **donduruldu**, düşük omurga LR, güçlü renk/pus/bulanıklık artırımı, label smoothing, **erken durdurma** |
| Karışık bölgeli batch = kolay negatif | **Aynı bölgeden, kareler arası ≥300 m mesafeli batch** (zor ama yanlış-negatifsiz) |
| Drive'a binlerce küçük JPG yazmak çok yavaş | Önbellek `/content`'te kurulur, Drive'a **tek zip** olarak yedeklenir |

v1 dosyaları (`checkpoints/`, `cache_256/`) **dokunulmadan** kalır; v2 kendi klasörlerini kullanır (`checkpoints_v2/`, `export_v2/`, `logs_v2/`, `cache_v2.zip`).
""")

md("## 1. Drive bağlantısı ve klasörler")
code(r"""
from pathlib import Path
import torch

from google.colab import drive
drive.mount('/content/drive')

DRIVE_DIR = Path('/content/drive/MyDrive/T3_Gemstone_VisLoc')
RUN = 'v2'
CKPT_DIR = DRIVE_DIR / f'checkpoints_{RUN}'
EXPORT_DIR = DRIVE_DIR / f'export_{RUN}'
LOG_DIR = DRIVE_DIR / f'logs_{RUN}'
LOCAL_CACHE = Path('/content/cache_v2')      # hızlı yerel disk
CACHE_ZIP = DRIVE_DIR / 'cache_v2.zip'       # Drive'da tek dosyalık yedek

for d in [DRIVE_DIR, CKPT_DIR, EXPORT_DIR, LOG_DIR, LOCAL_CACHE]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Cihaz:', DEVICE, '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU yok')
""")

md("## 2. Paketler")
code(r"""
!pip -q install rasterio onnx onnxruntime tqdm
""")

md(r"""
## 3. Önbellek varsa Drive'dan geri yükle, yoksa veri setini aç
Colab yeniden başlarsa `cache_v2.zip` Drive'dan açılır (dakikalar yerine saniyeler).
""")
code(r"""
import subprocess
import time
import pandas as pd

ZIP_PATH = Path('/content/drive/MyDrive/UAV-VisLoc/UAV_VisLoc_dataset.zip')
EXTRACT_DIR = Path('/content/UAV-VisLoc')
PAIRS_CSV = LOCAL_CACHE / 'pairs_index.csv'
GALLERY_CSV = LOCAL_CACHE / 'gallery_index.csv'
SCALE_JSON = LOCAL_CACHE / 'region_scales.json'


def cache_ready():
    return PAIRS_CSV.exists() and GALLERY_CSV.exists() and SCALE_JSON.exists()


if not cache_ready() and CACHE_ZIP.exists():
    print('Drive yedeğinden v2 önbelleği açılıyor:', CACHE_ZIP)
    t0 = time.time()
    subprocess.run(['unzip', '-q', '-o', str(CACHE_ZIP), '-d', '/content'], check=True)
    print(f'Açıldı ({time.time() - t0:.0f} sn)')

CACHE_READY = cache_ready()
DATASET_ROOT = None
sat_df = None

if CACHE_READY:
    print('v2 önbelleği hazır; veri seti zip açma adımı atlandı.')
else:
    assert ZIP_PATH.exists(), f'Zip dosyası bulunamadı: {ZIP_PATH}'
    found = list(EXTRACT_DIR.rglob('satellite*coordinates_range.csv')) if EXTRACT_DIR.exists() else []
    if not found:
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        print('Veri seti zip açılıyor...')
        t0 = time.time()
        subprocess.run(['unzip', '-q', '-o', str(ZIP_PATH), '-d', str(EXTRACT_DIR)], check=True)
        print(f'Açıldı ({time.time() - t0:.0f} sn)')
        found = list(EXTRACT_DIR.rglob('satellite*coordinates_range.csv'))
    assert found, 'satellite*coordinates_range.csv bulunamadı'
    DATASET_ROOT = found[0].parent
    sat_df = pd.read_csv(found[0])
    print('DATASET_ROOT:', DATASET_ROOT)
""")

md(r"""
## 4. Yardımcı fonksiyonlar
- Her bölgenin uydu haritası **bir kez** ~0,8 m/piksel çözünürlüğe indirilip `/content/maps_v2/` altına `.npy` olarak yazılır; kesimler bellekten yapılır (çok hızlı).
- Drone karesi **merkezden kare kırpılır** (esnetme yok).
""")
code(r"""
import math
import json
import random
import numpy as np
import cv2
import rasterio
from rasterio.enums import Resampling
from PIL import Image
from tqdm.auto import tqdm

Image.MAX_IMAGE_PIXELS = None

IMG_SIZE = 256
TRAIN_REGIONS = ['01', '02', '03', '04', '05', '06', '07', '08']
VAL_REGIONS = ['09']
TEST_REGIONS = ['10', '11']
ALL_REGIONS = TRAIN_REGIONS + VAL_REGIONS + TEST_REGIONS

MAP_MPP = 0.8          # bellekteki uydu haritasının çözünürlüğü (m/piksel)
GRID_STEP_M = 60.0     # doğrulama/test galeri karo aralığı
CORRIDOR_M = 400.0     # galeri yalnız uçuş izine bu mesafedeki noktalarda kurulur
SCALE_CANDIDATES = [100, 150, 200, 250, 300, 400, 500, 600, 800, 1000]  # denenen karo genişlikleri (m)
MAP_DIR = Path('/content/maps_v2')
MAP_DIR.mkdir(exist_ok=True)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def split_of(reg):
    return 'train' if reg in TRAIN_REGIONS else ('val' if reg in VAL_REGIONS else 'test')


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(np.asarray(lat2) - np.asarray(lat1))
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def find_col(cols, candidates):
    low = {c.lower().strip(): c for c in cols}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    raise KeyError(f'Sütun bulunamadı. Aranan: {candidates}, Mevcut: {list(cols)}')


def parse_sat_bounds(df):
    c_name = find_col(df.columns, ['mapname', 'filename', 'name'])
    c_lt_lat = find_col(df.columns, ['LT_lat_map', 'lt_lat', 'top_lat', 'lat_max'])
    c_lt_lon = find_col(df.columns, ['LT_lon_map', 'lt_lon', 'left_lon', 'lon_min'])
    c_rb_lat = find_col(df.columns, ['RB_lat_map', 'rb_lat', 'bottom_lat', 'lat_min'])
    c_rb_lon = find_col(df.columns, ['RB_lon_map', 'rb_lon', 'right_lon', 'lon_max'])
    return {str(r[c_name]).strip(): (float(r[c_lt_lat]), float(r[c_lt_lon]), float(r[c_rb_lat]), float(r[c_rb_lon]))
            for _, r in df.iterrows()}


SAT_BOUNDS = parse_sat_bounds(sat_df) if sat_df is not None else {}


def region_meta(reg):
    meta = pd.read_csv(DATASET_ROOT / reg / f'{reg}.csv')
    c_file = find_col(meta.columns, ['filename', 'image', 'name'])
    c_lat = find_col(meta.columns, ['lat', 'latitude'])
    c_lon = find_col(meta.columns, ['lon', 'longitude'])
    meta = meta.rename(columns={c_file: 'filename', c_lat: 'lat', c_lon: 'lon'})
    meta['filename'] = meta['filename'].astype(str).str.strip()
    meta['drone_src'] = meta['filename'].map(lambda f: DATASET_ROOT / reg / 'drone' / f)
    meta = meta[meta['drone_src'].map(lambda p: p.exists())]
    return meta.reset_index(drop=True)


def region_map_parts(reg):
    # Bölgenin TÜM uydu tif'leri ve her birinin kendi köşe koordinatı (EPSG:4326 georef).
    # Bazı bölgeler parçalara bölünmüş (ör. 09: satellite09_01-01, 01-02, 02-01, 02-02); hepsi mozaiklenir.
    parts = []
    tifs = sorted((DATASET_ROOT / reg).glob('satellite*.tif'))
    for t in tifs:
        with rasterio.open(t) as src:
            if src.crs is not None and src.crs.is_geographic:
                b = src.bounds
                parts.append((t, (b.top, b.left, b.bottom, b.right)))
    if not parts and tifs:
        keys = [k for k in SAT_BOUNDS if reg in k]
        if not keys:
            raise FileNotFoundError(f'Bölge {reg}: tif georef yok, CSV sınırı da yok')
        print(f'  [UYARI] Bölge {reg}: tif georef yok, CSV sınırı kullanılıyor ({tifs[0].name})')
        parts = [(tifs[0], SAT_BOUNDS[keys[0]])]
    if not parts:
        raise FileNotFoundError(f'Bölge {reg}: uydu tif bulunamadı')
    return parts


def load_region_map(reg):
    # Bölge uydu haritası (parçalar mozaiklenmiş) MAP_MPP çözünürlükte (H, W, 3) uint8; .npy önbellekli.
    npy, js = MAP_DIR / f'{reg}.npy', MAP_DIR / f'{reg}.json'
    if npy.exists() and js.exists():
        meta = json.loads(js.read_text())
        if meta.get('surum') == 3:
            return np.load(npy, mmap_mode='r'), meta
    parts = region_map_parts(reg)
    top, left = max(b[0] for _, b in parts), min(b[1] for _, b in parts)
    bottom, right = min(b[2] for _, b in parts), max(b[3] for _, b in parts)
    mid_lat = 0.5 * (top + bottom)
    w_m = float(haversine_m(mid_lat, left, mid_lat, right))
    h_m = float(haversine_m(top, left, bottom, left))
    W, H = int(round(w_m / MAP_MPP)), int(round(h_m / MAP_MPP))
    t0 = time.time()
    canvas = np.lib.format.open_memmap(npy, mode='w+', dtype=np.uint8, shape=(H, W, 3))
    for t, (bt, bl, bb, br) in parts:
        x0, x1 = int(round((bl - left) / (right - left) * W)), int(round((br - left) / (right - left) * W))
        y0, y1 = int(round((top - bt) / (top - bottom) * H)), int(round((top - bb) / (top - bottom) * H))
        if x1 <= x0 or y1 <= y0:
            continue
        with rasterio.open(t) as src:
            a = src.read([1, 2, 3], out_shape=(3, y1 - y0, x1 - x0), resampling=Resampling.average)
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        canvas[y0:y1, x0:x1] = np.transpose(a, (1, 2, 0))
    canvas.flush()
    del canvas
    meta = {'bounds': [top, left, bottom, right], 'H': H, 'W': W, 'w_m': w_m, 'h_m': h_m, 'surum': 3, 'parca': len(parts)}
    js.write_text(json.dumps(meta))
    m = region_meta(reg)
    kap = float(np.mean((m['lat'] <= top) & (m['lat'] >= bottom) & (m['lon'] >= left) & (m['lon'] <= right))) * 100
    print(f'  [harita] Bölge {reg}: {len(parts)} parça mozaik, {W}x{H} px ({w_m / 1000:.1f} x {h_m / 1000:.1f} km), '
          f'uçuşun %{kap:.0f}\'i içinde, {time.time() - t0:.0f} sn')
    return np.load(npy, mmap_mode='r'), meta


def map_crop(arr, meta, lat, lon, patch_m, out=IMG_SIZE):
    # (lat, lon) merkezli, patch_m x patch_m metrelik kuzey-yukarı uydu karosu; harita dışına taşarsa None.
    lt_lat, lt_lon, rb_lat, rb_lon = meta['bounds']
    H, W = meta['H'], meta['W']
    px = (lon - lt_lon) / (rb_lon - lt_lon) * W
    py = (lat - lt_lat) / (rb_lat - lt_lat) * H
    half = 0.5 * patch_m / MAP_MPP
    x0, y0 = int(round(px - half)), int(round(py - half))
    x1, y1 = int(round(px + half)), int(round(py + half))
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H or (x1 - x0) < 16:
        return None
    crop = np.asarray(arr[y0:y1, x0:x1])
    interp = cv2.INTER_AREA if crop.shape[0] > out else cv2.INTER_LINEAR
    return cv2.resize(crop, (out, out), interpolation=interp)


def load_drone_square(path, out=IMG_SIZE):
    # Merkezden kare kırpma (esnetme YOK) + yeniden boyutlandırma.
    im = Image.open(path)
    im.draft('RGB', (max(im.width // 4, out), max(im.height // 4, out)))
    im = im.convert('RGB')
    w, h = im.size
    s = min(w, h)
    x0, y0 = (w - s) // 2, (h - s) // 2
    return np.asarray(im.crop((x0, y0, x0 + s, y0 + s)).resize((out, out), Image.BILINEAR))


def texture_score(rgb):
    # Laplacian varyansı: su / düz tarla gibi özelliksiz karelerde çok düşük.
    g = rgb.astype(np.float32).mean(axis=2)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())
""")

md(r"""
## 5. Bölge bazlı ölçek kalibrasyonu (yalnız eğitim bölgeleri)
CSV'deki `height` deniz seviyesine göre olduğu için yerden yükseklik bilinmiyor; ama **bölge içinde irtifa neredeyse sabit**.
Her eğitim bölgesinde 48 çift için farklı karo genişlikleri denenir. Skor şudur: **doğru çiftin benzerliği − yanlış çiftlerin benzerliği**. Benzerlik ImageNet ResNet18 özellikleriyle ve 4 yönden en iyisi alınarak ölçülür.
En yüksek skoru veren genişlik o bölgenin ölçeği olur. Doğrulama ve test bölgelerinde gerçek konum **kullanılmaz**; bunun yerine eğitim ölçeklerinin dağılımından seçilen **çok ölçekli galeri** kullanılır.
Gerçek uçuşta ölçek, barometre ve kamera görüş açısından hesaplanır.
""")
code(r"""
import torch.nn.functional as F
from torchvision import models
import matplotlib.pyplot as plt

if CACHE_READY:
    REGION_SCALE = json.loads(SCALE_JSON.read_text())
else:
    _imnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    _imnet.fc = torch.nn.Identity()
    _imnet = _imnet.to(DEVICE).eval()
    _mean = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
    _std = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)

    @torch.no_grad()
    def _feats(arrs, bs=128):
        out = []
        for i in range(0, len(arrs), bs):
            t = torch.from_numpy(np.stack(arrs[i:i + bs])).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
            out.append(F.normalize(_imnet((t - _mean) / _std), dim=1))
        return torch.cat(out)

    def calibrate_region(reg, n=48):
        meta = region_meta(reg)
        meta = meta.sample(min(n, len(meta)), random_state=0).reset_index(drop=True)
        arr, mm = load_region_map(reg)
        drones = [load_drone_square(p) for p in meta['drone_src']]
        fd = _feats([np.ascontiguousarray(np.rot90(d, k)) for d in drones for k in range(4)]).view(len(drones), 4, -1)
        curve = {}
        for s in SCALE_CANDIDATES:
            sats, ok = [], []
            for i, r in meta.iterrows():
                c = map_crop(arr, mm, r['lat'], r['lon'], s)
                if c is not None:
                    sats.append(c)
                    ok.append(i)
            if len(ok) < 8:
                continue
            fs = _feats(sats)
            S = torch.einsum('nkd,md->nmk', fd[ok], fs).max(dim=2).values   # (m, m)
            m = S.shape[0]
            diag = S.diag().mean()
            off = (S.sum() - S.diag().sum()) / (m * m - m)
            curve[s] = float(diag - off)
        return curve

    curves, REGION_SCALE = {}, {}
    for reg in TRAIN_REGIONS:
        if not (DATASET_ROOT / reg).exists():
            print(f'[UYARI] Bölge {reg} yok, atlandı')
            continue
        try:
            c = calibrate_region(reg)
        except Exception as ex:  # bozuk bölge eğitimi durdurmasın
            print(f'[UYARI] Bölge {reg} kalibre edilemedi: {ex}')
            c = {}
        if len(c) < 3:
            print(f'[UYARI] Bölge {reg}: yeterli ölçek denenemedi ({len(c)}); bu bölge için ortanca ölçek kullanılacak')
            continue
        curves[reg] = c
        REGION_SCALE[reg] = int(max(c, key=c.get))
        flat = (max(c.values()) - min(c.values())) < 0.01
        print(f'Bölge {reg}: en iyi ölçek {REGION_SCALE[reg]:>5} m' + ('  [UYARI: eğri düz, güvenilmez]' if flat else '')
              + ' | ' + ' '.join(f'{s}:{v:+.3f}' for s, v in c.items()))

    v = np.array(list(REGION_SCALE.values()), dtype=float)
    REGION_SCALE['_gallery_scales'] = sorted({int(round(x / 50.0)) * 50
                                              for x in (np.percentile(v, 10), np.median(v), np.percentile(v, 90))})
    _ortanca = int(round(np.median(v) / 50.0)) * 50
    for reg in TRAIN_REGIONS:   # kalibre edilemeyen eğitim bölgeleri ortanca ölçekle girer
        if (DATASET_ROOT / reg).exists() and reg not in REGION_SCALE:
            REGION_SCALE[reg] = _ortanca
            print(f'Bölge {reg}: ortanca ölçek atandı ({_ortanca} m)')

    plt.figure(figsize=(7, 4))
    for reg, c in curves.items():
        plt.plot(list(c.keys()), list(c.values()), marker='o', label=reg)
    plt.xlabel('Uydu karo genişliği (m)')
    plt.ylabel('Ayırt edicilik (doğru − yanlış benzerlik)')
    plt.title('Bölge bazlı ölçek kalibrasyonu')
    plt.grid(alpha=0.3)
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(LOG_DIR / 'olcek_kalibrasyonu.png', dpi=130)
    plt.show()

    del _imnet
    torch.cuda.empty_cache()

GALLERY_SCALES = REGION_SCALE['_gallery_scales']
EVAL_PAIR_SCALE = GALLERY_SCALES[len(GALLERY_SCALES) // 2]
print('Eğitim bölge ölçekleri:', {k: v for k, v in REGION_SCALE.items() if not k.startswith('_')})
print('Doğrulama/test galeri ölçekleri:', GALLERY_SCALES, '| doğrulama çift ölçeği:', EVAL_PAIR_SCALE)
""")

md(r"""
## 6. v2 önbelleği: çiftler + çok ölçekli galeri (tek seferlik)
- Eğitim çiftleri: drone karesi (merkezden kare) + bölgenin kalibre ölçeğinde uydu karosu, ayrıca doku skoru.
- Doğrulama/test: drone kareleri + uçuş koridorunda (±400 m) 60 m aralıklı, `GALLERY_SCALES` ölçeklerinde galeri.
- Bitince `/content/cache_v2` → Drive'a `cache_v2.zip` olarak yedeklenir.
""")
code(r"""
from scipy.spatial import cKDTree

if CACHE_READY:
    pairs_df = pd.read_csv(PAIRS_CSV, dtype={'region': str})
    gallery_df = pd.read_csv(GALLERY_CSV, dtype={'region': str})
else:
    pair_rows, gal_rows = [], []
    for reg in ALL_REGIONS:
        if not (DATASET_ROOT / reg).exists():
            continue
        split = split_of(reg)
        meta = region_meta(reg)
        arr, mm = load_region_map(reg)
        scale = REGION_SCALE.get(reg, EVAL_PAIR_SCALE)
        out_d, out_s, out_g = (LOCAL_CACHE / reg / x for x in ('drone', 'sat', 'gallery'))
        for d in (out_d, out_s, out_g):
            d.mkdir(parents=True, exist_ok=True)

        for _, r in tqdm(meta.iterrows(), total=len(meta), desc=f'Bölge {reg} ({split}) çiftler'):
            sat = map_crop(arr, mm, r['lat'], r['lon'], scale)
            if sat is None:
                continue
            stem = Path(r['filename']).stem
            dimg = load_drone_square(r['drone_src'])
            Image.fromarray(dimg).save(out_d / f'{stem}.jpg', quality=92)
            Image.fromarray(sat).save(out_s / f'{stem}.jpg', quality=92)
            pair_rows.append({
                'region': reg, 'split': split, 'filename': r['filename'],
                'drone_path': f'{reg}/drone/{stem}.jpg', 'sat_path': f'{reg}/sat/{stem}.jpg',
                'lat': float(r['lat']), 'lon': float(r['lon']),
                'texture': texture_score(dimg), 'scale_m': scale,
            })

        if split in ('val', 'test'):
            lat0, lon0 = float(meta['lat'].mean()), float(meta['lon'].mean())
            m_lat, m_lon = 111320.0, 111320.0 * math.cos(math.radians(lat0))
            fxy = np.c_[(meta['lon'] - lon0) * m_lon, (meta['lat'] - lat0) * m_lat]
            xs = np.arange(fxy[:, 0].min() - CORRIDOR_M, fxy[:, 0].max() + CORRIDOR_M + 1, GRID_STEP_M)
            ys = np.arange(fxy[:, 1].min() - CORRIDOR_M, fxy[:, 1].max() + CORRIDOR_M + 1, GRID_STEP_M)
            gx, gy = np.meshgrid(xs, ys)
            pts = np.c_[gx.ravel(), gy.ravel()]
            dist, _ = cKDTree(fxy).query(pts)
            pts = pts[dist <= CORRIDOR_M]
            gid = 0
            for x, y in tqdm(pts, desc=f'Bölge {reg} galeri ({len(pts)} nokta x {len(GALLERY_SCALES)} ölçek)'):
                glat, glon = lat0 + y / m_lat, lon0 + x / m_lon
                for s in GALLERY_SCALES:
                    c = map_crop(arr, mm, glat, glon, s)
                    if c is None:
                        continue
                    name = f'g{gid:06d}_s{s}.jpg'
                    Image.fromarray(c).save(out_g / name, quality=90)
                    gal_rows.append({'region': reg, 'split': split, 'sat_path': f'{reg}/gallery/{name}',
                                     'lat': float(glat), 'lon': float(glon), 'scale_m': s})
                gid += 1
        del arr

    pairs_df = pd.DataFrame(pair_rows)
    gallery_df = pd.DataFrame(gal_rows)
    pairs_df.to_csv(PAIRS_CSV, index=False)
    gallery_df.to_csv(GALLERY_CSV, index=False)
    SCALE_JSON.write_text(json.dumps(REGION_SCALE))   # en son yazılır: önbellek "tamam" işareti
    print('Önbellek kuruldu. Drive yedeği alınıyor...')
    t0 = time.time()
    subprocess.run(f'cd /content && rm -f "{CACHE_ZIP}" && zip -q -r -0 "{CACHE_ZIP}" cache_v2', shell=True, check=True)
    print(f'Yedeklendi: {CACHE_ZIP} ({time.time() - t0:.0f} sn)')

print(pairs_df.groupby(['split', 'region']).size().rename('cift').to_string())
print('\nGaleri karo sayıları:\n', gallery_df.groupby(['region', 'scale_m']).size().to_string())
print('\nDoku skoru (eğitim) yüzdelikleri:', pairs_df[pairs_df.split == 'train']['texture'].quantile([.02, .05, .1, .5]).round(1).to_dict())
""")

md("## 7. Görsel kontrol: üst satır drone (merkezden kare), alt satır uydu karosu")
code(r"""
def show_pairs(df, title, n=6, seed=1):
    s = df.sample(min(n, len(df)), random_state=seed)
    fig, ax = plt.subplots(2, len(s), figsize=(3 * len(s), 6))
    fig.suptitle(title)
    for i, (_, r) in enumerate(s.iterrows()):
        ax[0, i].imshow(Image.open(LOCAL_CACHE / r['drone_path']))
        ax[0, i].set_title(f"{r['region']} | doku {r['texture']:.0f}", fontsize=9)
        ax[1, i].imshow(Image.open(LOCAL_CACHE / r['sat_path']))
        ax[1, i].set_title(f"{r['scale_m']} m", fontsize=9)
        ax[0, i].axis('off')
        ax[1, i].axis('off')
    plt.tight_layout()
    plt.show()


show_pairs(pairs_df[pairs_df.split == 'train'], 'Eğitim (bölgeye özel ölçek)')
show_pairs(pairs_df[pairs_df.split == 'val'], f'Doğrulama (gösterim ölçeği {EVAL_PAIR_SCALE} m)')
show_pairs(pairs_df[pairs_df.split == 'train'].nsmallest(30, 'texture'), 'En düşük doku skorlu eğitim kareleri (ayıklanacaklar)')
""")

md(r"""
## 8. Model, artırımlar, örnekleyici ve değerlendirme
**TIDL notları:** Omurga yine `ResNet18 + GlobalAvgPool + Linear(512→256)` (sabit `1×3×256×256`), L2 norm ONNX dışında.
**Dairesel maske** ön işlemenin parçasıdır (kartta da aynısı uygulanır: `x/255 → maske → normalize`).
Döndürme 90°'nin katları ve ±15° ile yapılır; maske sayesinde köşelerde siyah artefakt oluşmaz. Çıkarımda sorgu 4 yönde gönderilir ve en iyisi alınır (TTA). Gerçek uçuşta yön pusuladan bilindiği için tek geçiş yeterli olur.
""")
code(r"""
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms


class CircleMask:
    def __init__(self, size=IMG_SIZE):
        yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
        c = (size - 1) / 2.0
        self.mask = (((yy - c) ** 2 + (xx - c) ** 2) <= (size / 2.0) ** 2).float().unsqueeze(0)

    def __call__(self, t):
        return t * self.mask


class RandRot90Jitter:
    def __init__(self, jitter_deg=15.0):
        self.j = jitter_deg

    def __call__(self, img):
        return img.rotate(90 * random.randint(0, 3) + random.uniform(-self.j, self.j), resample=Image.BILINEAR)


class RandomHaze:
    def __init__(self, p=0.3, amount=(0.1, 0.4)):
        self.p, self.amount = p, amount

    def __call__(self, t):
        if random.random() < self.p:
            a = random.uniform(*self.amount)
            t = t * (1 - a) + a * 0.85
        return t


MASK = CircleMask()
NORM = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

train_drone_tf = transforms.Compose([
    RandRot90Jitter(15),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
    transforms.ColorJitter(0.35, 0.35, 0.3, 0.05),
    transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(), RandomHaze(0.3), MASK, NORM,
])
train_sat_tf = transforms.Compose([
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.02),
    transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
    transforms.ToTensor(), MASK, NORM,
])
eval_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), MASK, NORM])


class PairDataset(Dataset):
    def __init__(self, df, root_dir, drone_tf, sat_tf):
        self.df, self.root, self.drone_tf, self.sat_tf = df.reset_index(drop=True), Path(root_dir), drone_tf, sat_tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        return (self.drone_tf(Image.open(self.root / r['drone_path']).convert('RGB')),
                self.sat_tf(Image.open(self.root / r['sat_path']).convert('RGB')))


class SingleImageDataset(Dataset):
    def __init__(self, df, col_path, root_dir, tf):
        self.df, self.col, self.root, self.tf = df.reset_index(drop=True), col_path, Path(root_dir), tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        return self.tf(Image.open(self.root / r[self.col]).convert('RGB')), float(r['lat']), float(r['lon'])


class SpacedRegionBatchSampler(Sampler):
    # Her batch TEK bölgeden gelir (zor negatifler) ve batch içindeki kareler arası >= min_dist_m
    # (ardışık/örtüşen kareler yanlış negatif olmasın).
    def __init__(self, df, batch_size=64, min_dist_m=300.0, min_batch=16, seed=0):
        self.bs, self.min_d, self.min_batch, self.seed = batch_size, min_dist_m, min_batch, seed
        self.groups = {}
        for reg, sub in df.groupby('region'):
            lat0 = sub['lat'].mean()
            xy = np.c_[(sub['lon'] - sub['lon'].mean()) * 111320.0 * math.cos(math.radians(lat0)),
                       (sub['lat'] - lat0) * 111320.0]
            self.groups[reg] = (sub.index.to_numpy(), xy)
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rng = np.random.default_rng(self.seed + epoch)
        batches = []
        for idx, xy in self.groups.values():
            remaining = list(rng.permutation(len(idx)))
            while len(remaining) >= self.min_batch:
                batch, rest = [], []
                for j in remaining:
                    if len(batch) < self.bs and (not batch or np.min(np.hypot(*(xy[batch] - xy[j]).T)) >= self.min_d):
                        batch.append(j)
                    else:
                        rest.append(j)
                if len(batch) < self.min_batch:
                    break
                batches.append([int(idx[j]) for j in batch])
                remaining = rest
        rng.shuffle(batches)
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)


class GemstoneGeoNet(nn.Module):
    # T3-GEM-O1 (TIDL SDK 11.00) için saf Conv+BN+ReLU+Pool+Gemm. conv1, bn1, layer1, layer2 dondurulur.
    FREEZE_IDX = (0, 1, 4, 5)

    def __init__(self, emb_dim=256, pretrained=True, freeze=True):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool,
                                      base.layer1, base.layer2, base.layer3, base.layer4, base.avgpool)
        self.head = nn.Linear(512, emb_dim)
        self.freeze = freeze
        if freeze:
            for i in self.FREEZE_IDX:
                for p in self.features[i].parameters():
                    p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze and mode:
            for i in self.FREEZE_IDX:
                self.features[i].eval()   # donmuş BN istatistikleri sabit kalsın
        return self

    def backbone_trainable_params(self):
        return [p for p in self.features.parameters() if p.requires_grad]

    def forward(self, x):
        return self.head(torch.flatten(self.features(x), 1))   # ham embedding (L2 norm ONNX dışında)


class SymmetricInfoNCE(nn.Module):
    def __init__(self, init_temp=0.07, label_smoothing=0.1):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp)))
        self.ls = label_smoothing

    def forward(self, emb_drone, emb_sat):
        z_d, z_s = F.normalize(emb_drone, dim=1), F.normalize(emb_sat, dim=1)
        logits = self.logit_scale.exp().clamp(max=100.0) * (z_d @ z_s.t())
        labels = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels, label_smoothing=self.ls)
                      + F.cross_entropy(logits.t(), labels, label_smoothing=self.ls))


@torch.no_grad()
def embed_df(model, df, col, tta=False, bs=128):
    dl = DataLoader(SingleImageDataset(df, col, LOCAL_CACHE, eval_tf), batch_size=bs, shuffle=False, num_workers=2)
    out = []
    for x, _, _ in dl:
        x = x.to(DEVICE, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda')):
            e = torch.stack([model(torch.rot90(x, k, (2, 3))) for k in range(4)], dim=1) if tta else model(x)
        out.append(F.normalize(e.float(), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def evaluate_gps(model, q_df, g_df, top_k=3, chunk=128):
    model.eval()
    Q = embed_df(model, q_df, 'drone_path', tta=True)        # (Nq, 4, D)
    G = embed_df(model, g_df, 'sat_path').to(DEVICE)         # (Ng, D)
    g_lat, g_lon = g_df['lat'].to_numpy(), g_df['lon'].to_numpy()
    q_lat, q_lon = q_df['lat'].to_numpy(), q_df['lon'].to_numpy()
    k_need = min(64, len(g_df))
    ix_all, sv_all = [], []
    for i in range(0, len(Q), chunk):
        s = torch.einsum('qkd,gd->qgk', Q[i:i + chunk].to(DEVICE), G).max(dim=2).values
        v, ix = s.topk(k_need, dim=1)
        ix_all.append(ix.cpu())
        sv_all.append(v.cpu())
    ix, sv = torch.cat(ix_all).numpy(), torch.cat(sv_all).numpy()
    err1 = haversine_m(q_lat, q_lon, g_lat[ix[:, 0]], g_lon[ix[:, 0]])
    # Top-k: en iyi karo + ona 120 m içindeki en iyi komşular (kartta src/visloc.py HaritaDB.ara ile aynı kural)
    plat, plon = np.empty(len(ix)), np.empty(len(ix))
    for j in range(len(ix)):
        yakin = haversine_m(g_lat[ix[j, 0]], g_lon[ix[j, 0]], g_lat[ix[j]], g_lon[ix[j]]) <= 120.0
        sec, ss = ix[j][yakin][:top_k], sv[j][yakin][:top_k]
        w = np.exp((ss - ss[0]) * 10.0)
        w /= w.sum()
        plat[j], plon[j] = (w * g_lat[sec]).sum(), (w * g_lon[sec]).sum()
    errk = haversine_m(q_lat, q_lon, plat, plon)
    err5 = haversine_m(q_lat[:, None], q_lon[:, None], g_lat[ix[:, :5]], g_lon[ix[:, :5]]).min(axis=1)
    return {
        'median_err_m': float(np.median(err1)), 'mean_err_m': float(np.mean(err1)),
        'median_err_topk_m': float(np.median(errk)),
        'acc_25m': float(np.mean(err1 <= 25) * 100), 'acc_50m': float(np.mean(err1 <= 50) * 100),
        'acc_100m': float(np.mean(err1 <= 100) * 100), 'top5_50m': float(np.mean(err5 <= 50) * 100),
        'errors_m': err1, 'errors_topk_m': errk,
    }


@torch.no_grad()
def pair_recall(model, df, n=512):
    # Ezber göstergesi: eğitim çiftlerinde R@k (doğrulamadaki galeri metriğiyle birlikte izlenir).
    model.eval()
    sub = df.sample(min(n, len(df)), random_state=0)
    D, S = embed_df(model, sub, 'drone_path', tta=True), embed_df(model, sub, 'sat_path')
    rank = torch.einsum('qkd,gd->qgk', D, S).max(-1).values.argsort(dim=1, descending=True)
    gt = torch.arange(len(sub))[:, None]
    return {f'R@{k}': round((rank[:, :k] == gt).any(1).float().mean().item() * 100, 1) for k in (1, 5, 10)}
""")

md(r"""
## 9. Eğitim (kopmaya dayanıklı, erken durdurmalı)
Colab koparsa **Hücre 1, 2, 3, 4, 5, 6, 8 ve 9'u** tekrar çalıştır. Önbellek zip'ten açılır, eğitim `last_ckpt.pt`'den devam eder.
Her epoch'ta iki şeye bakılır: eğitim R@1 (ezber göstergesi) ve doğrulama medyan hatası. En iyi model **doğrulama %<50 m** ile seçilir (yarışma metriği); bu değer `PATIENCE` epoch boyunca iyileşmezse eğitim durur.
""")
code(r"""
EPOCHS = 20
BATCH_SIZE = 64
MIN_DIST_M = 300.0
LR_BACKBONE = 5e-5
LR_HEAD = 5e-4
EMB_DIM = 256
PATIENCE = 6
TEX_Q = 0.07          # eğitimde doku skoru en düşük %7 ayıklanır

train_all = pairs_df[pairs_df.split == 'train']
tex_thr = float(train_all['texture'].quantile(TEX_Q))
train_df = train_all[train_all['texture'] > tex_thr].reset_index(drop=True)
val_df = pairs_df[pairs_df.split == 'val'].reset_index(drop=True)
val_gal = gallery_df[gallery_df.split == 'val'].reset_index(drop=True)
print(f'Eğitim: {len(train_df)} çift ({len(train_all) - len(train_df)} özelliksiz kare ayıklandı, eşik {tex_thr:.1f}) | '
      f'Doğrulama: {len(val_df)} sorgu, {len(val_gal)} galeri karosu')

sampler = SpacedRegionBatchSampler(train_df, BATCH_SIZE, MIN_DIST_M)
train_loader = DataLoader(PairDataset(train_df, LOCAL_CACHE, train_drone_tf, train_sat_tf),
                          batch_sampler=sampler, num_workers=2, pin_memory=True)
_used = sum(len(b) for b in sampler._batches)
print(f'Epoch başına {len(sampler)} batch, {_used}/{len(train_df)} kare kullanılıyor (mesafe kuralı; her epoch farklı kareler)')

model = GemstoneGeoNet(emb_dim=EMB_DIM, pretrained=True, freeze=True).to(DEVICE)
criterion = SymmetricInfoNCE().to(DEVICE)
optimizer = torch.optim.AdamW([
    {'params': model.backbone_trainable_params(), 'lr': LR_BACKBONE},
    {'params': list(model.head.parameters()) + list(criterion.parameters()), 'lr': LR_HEAD},
], weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE.type == 'cuda'))

LAST_CKPT, BEST_CKPT, HIST_CSV = CKPT_DIR / 'last_ckpt.pt', CKPT_DIR / 'best_model.pt', LOG_DIR / 'history.csv'
start_epoch, best_median_m, bad_epochs, history = 1, float('inf'), 0, []
best_acc50 = -1.0   # en iyi model: doğrulama %<50 m (yarışma metriği); medyan km düzeyindeyken gürültülü

if LAST_CKPT.exists():
    ckpt = torch.load(LAST_CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model'])
    criterion.load_state_dict(ckpt['criterion'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    start_epoch, best_median_m = ckpt['epoch'] + 1, ckpt['best_median_m']
    best_acc50 = ckpt.get('best_acc50', -1.0)
    bad_epochs = ckpt.get('bad_epochs', 0) if 'best_acc50' in ckpt else 0
    if HIST_CSV.exists():
        history = pd.read_csv(HIST_CSV).to_dict('records')
    print(f'[DEVAM] Epoch {start_epoch}\'den devam (en iyi %<50m {best_acc50:.1f}, sabır {bad_epochs}/{PATIENCE})')
else:
    print('[YENİ] v2 eğitimi sıfırdan başlıyor')

for epoch in range(start_epoch, EPOCHS + 1):
    if bad_epochs >= PATIENCE:
        print('Erken durdurma koşulu zaten sağlanmış.')
        break
    sampler.set_epoch(epoch)
    model.train()
    running = 0.0
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{EPOCHS}', leave=False)
    for d_imgs, s_imgs in pbar:
        d_imgs, s_imgs = d_imgs.to(DEVICE, non_blocking=True), s_imgs.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda')):
            loss = criterion(model(d_imgs), model(s_imgs))
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running += loss.item()
        pbar.set_postfix(loss=f'{loss.item():.3f}')
    scheduler.step()
    avg_loss = running / max(len(train_loader), 1)

    m = evaluate_gps(model, val_df, val_gal)
    tr = pair_recall(model, train_df)
    row = {'epoch': epoch, 'train_loss': avg_loss, 'train_R@1': tr['R@1'], 'train_R@10': tr['R@10'],
           'val_median_m': m['median_err_m'], 'val_median_topk_m': m['median_err_topk_m'],
           'val_acc_50m': m['acc_50m'], 'val_acc_100m': m['acc_100m'], 'val_top5_50m': m['top5_50m']}
    history.append(row)
    pd.DataFrame(history).to_csv(HIST_CSV, index=False)
    print(f"Epoch {epoch:02d} | Loss {avg_loss:.3f} | Train R@1 %{tr['R@1']:.0f} | "
          f"Val medyan {m['median_err_m']:.0f} m (top-k {m['median_err_topk_m']:.0f} m) | "
          f"<50m %{m['acc_50m']:.1f} | <100m %{m['acc_100m']:.1f} | Top5<50m %{m['top5_50m']:.1f}")

    best_median_m = min(best_median_m, m['median_err_m'])
    if m['acc_50m'] > best_acc50:
        best_acc50, bad_epochs = m['acc_50m'], 0
        torch.save({'model': model.state_dict(), 'emb_dim': EMB_DIM, 'epoch': epoch, 'val_median_m': m['median_err_m'],
                    'val_acc_50m': best_acc50, 'gallery_scales': GALLERY_SCALES, 'region_scale': REGION_SCALE}, BEST_CKPT)
        print(f"  -> Yeni en iyi model (%<50m {best_acc50:.1f}, medyan {m['median_err_m']:.0f} m)")
    else:
        bad_epochs += 1
    torch.save({'epoch': epoch, 'model': model.state_dict(), 'criterion': criterion.state_dict(),
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'best_median_m': best_median_m, 'best_acc50': best_acc50, 'bad_epochs': bad_epochs}, LAST_CKPT)
    if bad_epochs >= PATIENCE:
        print(f'Erken durdurma: {PATIENCE} epoch boyunca iyileşme yok.')
        break
""")

md("## 10. Görülmemiş test bölgelerinde (`10`, `11`) final ölçüm")
code(r"""
best_state = torch.load(BEST_CKPT, map_location=DEVICE, weights_only=False)
model.load_state_dict(best_state['model'])
model.eval()
print(f"En iyi model: epoch {best_state['epoch']} (doğrulama %<50 m {best_state.get('val_acc_50m', float('nan')):.1f}, medyan {best_state['val_median_m']:.0f} m)")

test_df = pairs_df[pairs_df.split == 'test'].reset_index(drop=True)
test_gal = gallery_df[gallery_df.split == 'test'].reset_index(drop=True)

for reg in sorted(test_df['region'].unique()):
    q_sub = test_df[test_df['region'] == reg].reset_index(drop=True)
    g_sub = test_gal[test_gal['region'] == reg].reset_index(drop=True)
    res = evaluate_gps(model, q_sub, g_sub)
    print(f'=== TEST BÖLGE {reg} ({len(q_sub)} sorgu, {len(g_sub)} galeri karosu) ===')
    print(f"  Medyan (top-1): {res['median_err_m']:.1f} m | Medyan (top-k): {res['median_err_topk_m']:.1f} m")
    print(f"  %<25 m: {res['acc_25m']:.1f} | %<50 m: {res['acc_50m']:.1f} | %<100 m: {res['acc_100m']:.1f} | Top-5<50 m: {res['top5_50m']:.1f}")
    plt.figure(figsize=(6, 4))
    for key, lab in (('errors_m', 'top-1'), ('errors_topk_m', 'top-k ağırlıklı')):
        e = np.sort(res[key])
        plt.plot(e, np.arange(1, len(e) + 1) / len(e) * 100, lw=2, label=lab)
    plt.xlim(0, 500)
    plt.xlabel('Konum hatası (m)')
    plt.ylabel('Kümülatif (%)')
    plt.title(f'Test bölge {reg} — hata CDF')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOG_DIR / f'test_bolge_{reg}_cdf.png', dpi=150)
    plt.show()
""")

md(r"""
## 11. T3-GEM-O1 için dışa aktarma: ONNX + kalibrasyon seti + ön işleme tanımı + örnek harita veritabanı
- `gemstone_visloc_resnet18.onnx`: sabit `(1, 3, 256, 256)`, opset 13.
- `calib_images/`: 75 drone + 75 uydu karesi, **maskelenmiş** (TIDL INT8 kalibrasyonu iki alanı da görsün).
- `preprocess.json`: kartta birebir aynı ön işleme için (boyut, maske, mean/std, galeri ölçekleri).
- `harita_db_bolge_*.npz`: **yalnız PC testi için** (FP32). ⚠️ Kartta veritabanı **aynı TIDL modeliyle yeniden üretilmeli**; INT8 sorgu ile FP32 veritabanı uyuşmaz.
""")
code(r"""
import shutil
import onnx
import onnxruntime as ort

model_cpu = GemstoneGeoNet(emb_dim=EMB_DIM, pretrained=False, freeze=False).cpu().eval()
model_cpu.load_state_dict(best_state['model'])
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
onnx_path = EXPORT_DIR / 'gemstone_visloc_resnet18.onnx'
torch.onnx.export(model_cpu, dummy, str(onnx_path), export_params=True, opset_version=13,
                  do_constant_folding=True, input_names=['image'], output_names=['embedding'],
                  dynamo=False)   # klasik dışa aktarıcı: tek dosya, opset 13 (TIDL 11.00 için güvenli)
onnx.checker.check_model(onnx.load(str(onnx_path)))
sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
with torch.no_grad():
    max_diff = float(np.max(np.abs(model_cpu(dummy).numpy() - sess.run(None, {'image': dummy.numpy()})[0])))
print(f'ONNX doğrulandı: {onnx_path} ({onnx_path.stat().st_size / 1024 ** 2:.1f} MB) | max_abs_diff = {max_diff:.2e}')

calib_dir = EXPORT_DIR / 'calib_images'
shutil.rmtree(calib_dir, ignore_errors=True)
calib_dir.mkdir()
mask_np = MASK.mask[0].numpy()[..., None]
picks = [(LOCAL_CACHE / p) for p in train_df.sample(75, random_state=42)['drone_path']]
picks += [(LOCAL_CACHE / p) for p in train_df.sample(75, random_state=43)['sat_path']]
for i, p in enumerate(picks):
    a = np.asarray(Image.open(p).convert('RGB').resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
    Image.fromarray((a * mask_np).astype(np.uint8)).save(calib_dir / f'calib_{i:03d}.png')
print(f'Kalibrasyon seti: {calib_dir} ({len(picks)} görüntü)')

(EXPORT_DIR / 'preprocess.json').write_text(json.dumps({
    'img_size': IMG_SIZE, 'color': 'RGB', 'scale': '1/255', 'circle_mask': True,
    'mean': IMAGENET_MEAN, 'std': IMAGENET_STD, 'drone_crop': 'center_square',
    'gallery_scales_m': GALLERY_SCALES, 'grid_step_m': GRID_STEP_M,
    'region_scale_m': {k: v for k, v in REGION_SCALE.items() if not k.startswith('_')},
    'l2_norm': 'onnx_disinda', 'tta_rot90': 4,
}, indent=2))
print('preprocess.json yazıldı')

for reg in sorted(test_gal['region'].unique()):
    g_sub = test_gal[test_gal['region'] == reg].reset_index(drop=True)
    embs = embed_df(model, g_sub, 'sat_path').numpy().astype(np.float16)
    db_path = EXPORT_DIR / f'harita_db_bolge_{reg}.npz'
    np.savez_compressed(db_path, embeddings=embs, lats=g_sub['lat'].to_numpy(), lons=g_sub['lon'].to_numpy(),
                        scales=g_sub['scale_m'].to_numpy())
    print(f'PC test veritabanı: {db_path} ({len(g_sub)} karo, {db_path.stat().st_size / 1024 ** 2:.2f} MB)')
""")


md(r"""
## 12. Yarışma `test-seti/` paketi (görülmemiş test bölgeleri 10 ve 11)
Şartnamedeki "Diğer" görev biçimi kullanılır; biçim, takım README'sinde açıklanır. En fazla **500 sorgu** olur (önerilen sınır). Her bölgeden ardışık kareler alınır.
- `ornekler/<bolge>_<kare>.jpg`: 256×256 drone karesi, merkezden kare kırpılmış (eğitim önbelleğiyle birebir aynı).
- `etiketler.csv`: `dosya_adi,enlem,boylam,bolge`.
- `harita/<bolge>.jpg` ve `.json`: uçuş koridorunu kapsayan kuzey-yukarı uydu haritası; `bounds` alanı ve 0,8 m/px çözünürlük.
- `harita/<bolge>_noktalar.csv`: veritabanı karo merkezleri. Kartta `degerlendir.sh` veritabanını **TIDL modelle kendisi üretir**.

Çıktı Drive'a `export_v2/test-seti.zip` olarak yazılır. ⚠️ UAV-VisLoc lisansı alt kümenin repoda paylaşılmasına izin veriyor mu, teslimden önce kontrol edin.
""")
code(r"""
import re
import csv

TEST_MAX = 500
TS_DIR = Path('/content/test-seti')
shutil.rmtree(TS_DIR, ignore_errors=True)
(TS_DIR / 'ornekler').mkdir(parents=True)
(TS_DIR / 'harita').mkdir()


def ensure_regions(regs):
    # Önbellek zip'ten açıldıysa ham veri yoktur: yalnız gereken bölgeleri zip'ten çıkar.
    global DATASET_ROOT, SAT_BOUNDS
    if DATASET_ROOT is not None and all((DATASET_ROOT / r).exists() for r in regs):
        return
    pats = [p for r in regs for p in (f'*/{r}/*', f'{r}/*')] + ['*coordinates_range.csv']
    subprocess.run(['unzip', '-q', '-o', str(ZIP_PATH), *pats, '-d', str(EXTRACT_DIR)], check=False)
    found = list(EXTRACT_DIR.rglob('satellite*coordinates_range.csv'))
    DATASET_ROOT = found[0].parent
    SAT_BOUNDS = parse_sat_bounds(pd.read_csv(found[0]))


def safe(s):
    return re.sub(r'[^a-z0-9_-]', '_', s.lower())


test_regs = sorted(test_df['region'].unique(), key=lambda r: (test_df['region'] == r).sum())
eksik = [r for r in test_regs if not (MAP_DIR / f'{r}.npy').exists()]
if eksik:
    ensure_regions(eksik)

rows, budget = [], TEST_MAX
for j, reg in enumerate(test_regs):
    q = test_df[test_df['region'] == reg].sort_values('filename').reset_index(drop=True)
    n = min(len(q), budget // (len(test_regs) - j))
    start = (len(q) - n) // 2
    q = q.iloc[start:start + n]
    budget -= n
    for _, r in q.iterrows():
        ad = f"{reg}_{safe(Path(r['drone_path']).stem)}.jpg"
        shutil.copy2(LOCAL_CACHE / r['drone_path'], TS_DIR / 'ornekler' / ad)
        rows.append({'dosya_adi': ad, 'enlem': f"{r['lat']:.7f}", 'boylam': f"{r['lon']:.7f}", 'bolge': reg})

    # Galeri noktaları: seçilen kareler çevresindeki koridor
    g = gallery_df[(gallery_df['region'] == reg)].drop_duplicates(['lat', 'lon'])
    lat0 = q['lat'].mean()
    m_lat, m_lon = 111320.0, 111320.0 * math.cos(math.radians(lat0))
    qxy = np.c_[q['lon'] * m_lon, q['lat'] * m_lat]
    gxy = np.c_[g['lon'] * m_lon, g['lat'] * m_lat]
    d, _ = cKDTree(qxy).query(gxy)
    g = g[d <= CORRIDOR_M]
    with open(TS_DIR / 'harita' / f'{reg}_noktalar.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['enlem', 'boylam'])
        w.writerows((f'{a:.7f}', f'{b:.7f}') for a, b in zip(g['lat'], g['lon']))

    # Koridor haritası (noktalar + en büyük karo yarı genişliği + pay)
    arr, mm = load_region_map(reg)
    lt_lat, lt_lon, rb_lat, rb_lon = mm['bounds']
    H, W = mm['H'], mm['W']
    pay = (max(GALLERY_SCALES) / 2.0 + 60.0) / MAP_MPP
    px = (g['lon'].to_numpy() - lt_lon) / (rb_lon - lt_lon) * W
    py = (g['lat'].to_numpy() - lt_lat) / (rb_lat - lt_lat) * H
    x0, x1 = max(int(px.min() - pay), 0), min(int(px.max() + pay) + 1, W)
    y0, y1 = max(int(py.min() - pay), 0), min(int(py.max() + pay) + 1, H)
    Image.fromarray(np.asarray(arr[y0:y1, x0:x1])).save(TS_DIR / 'harita' / f'{reg}.jpg', quality=90)
    sub_bounds = [lt_lat + y0 / H * (rb_lat - lt_lat), lt_lon + x0 / W * (rb_lon - lt_lon),
                  lt_lat + y1 / H * (rb_lat - lt_lat), lt_lon + x1 / W * (rb_lon - lt_lon)]
    (TS_DIR / 'harita' / f'{reg}.json').write_text(json.dumps(
        {'bounds': sub_bounds, 'mpp': MAP_MPP, 'kaynak': f'UAV-VisLoc bölge {reg} uydu haritası (yeniden örneklenmiş)'}))
    mb = (TS_DIR / 'harita' / f'{reg}.jpg').stat().st_size / 1024 ** 2
    print(f'Bölge {reg}: {n} sorgu, {len(g)} galeri noktası, harita {x1 - x0}x{y1 - y0} px ({mb:.1f} MB)'
          + ('  [UYARI: 50 MB üstü]' if mb > 50 else ''))

with open(TS_DIR / 'etiketler.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['dosya_adi', 'enlem', 'boylam', 'bolge'])
    w.writeheader()
    w.writerows(rows)

(TS_DIR / 'README.md').write_text(
    '# test-seti/\n\nGörev: aşağı bakan İHA karesinden uydu haritası eşleştirmesiyle konum (enlem, boylam) tahmini '
    '(şartnamedeki "Diğer" biçimi).\n\n'
    '- `ornekler/`: 256x256 JPG İHA kareleri (merkezden kare kırpılmış). Eğitimde KULLANILMAYAN UAV-VisLoc '
    'bölgeleri: ' + ', '.join(test_regs) + '.\n'
    '- `etiketler.csv`: `dosya_adi,enlem,boylam,bolge` (WGS84, derece).\n'
    '- `harita/<bolge>.jpg` + `.json`: kuzey-yukarı uydu haritası; `bounds` = [sol-üst enlem, sol-üst boylam, '
    'sağ-alt enlem, sağ-alt boylam], `mpp` = metre/piksel.\n'
    '- `harita/<bolge>_noktalar.csv`: konum veritabanı karo merkezleri (`enlem,boylam`). Veritabanı '
    '`degerlendir.sh` tarafından kartta, aynı TIDL modelle üretilir.\n', encoding='utf-8')

zip_out = EXPORT_DIR / 'test-seti.zip'
subprocess.run(f'cd /content && rm -f "{zip_out}" && zip -q -r "{zip_out}" test-seti', shell=True, check=True)
print(f'{len(rows)} sorgu | paket: {zip_out} ({zip_out.stat().st_size / 1024 ** 2:.1f} MB)')
""")


def to_nb(cells):
    nb_cells = []
    for i, (kind, src) in enumerate(cells):
        lines = src.split("\n")
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        c = {"cell_type": kind, "id": f"cell-{i}", "metadata": {}, "source": source}
        if kind == "code":
            c["execution_count"] = None
            c["outputs"] = []
        nb_cells.append(c)
    return {
        "cells": nb_cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# Sözdizimi denetimi (! ile başlayan kabuk satırları hariç)
for i, (kind, src) in enumerate(cells):
    if kind != "code":
        continue
    py = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith("!"))
    try:
        ast.parse(py)
    except SyntaxError as e:
        sys.exit(f"Hücre {i} sözdizimi hatası: {e}")

out = sys.argv[1]
with open(out, "w", encoding="utf-8") as f:
    json.dump(to_nb(cells), f, ensure_ascii=False, indent=1)
print(f"OK: {out} ({len(cells)} hücre, kod hücreleri sözdizimi temiz)")
