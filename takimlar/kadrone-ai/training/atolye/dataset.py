"""Veri yollari ve fiziksel parca bazinda veri sizintisi kontrolu."""
from pathlib import Path
import re
from PIL import Image, ImageOps
import numpy as np

SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def group_dir(root, split, part):
    if split not in SPLITS or not re.fullmatch(r"[a-zA-Z0-9_-]+", part):
        raise ValueError("Gecersiz bolum/parca kodu. Harf, rakam, tire ve alt cizgi kullanin.")
    root = Path(root)
    for other in SPLITS:
        if other != split and (root / other).exists():
            if any(p.is_dir() and p.name.casefold() == part.casefold() for p in (root / other).iterdir()):
                raise ValueError(f"{part} zaten {other} bolumunde. Ayni fiziksel parcayi bolmeyin.")
    path = root / split / part.lower()
    for sub in ("images", "masks"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path

def pairs(root, split, require_masks=True):
    root = Path(root)
    if split not in SPLITS:
        raise ValueError(split)
    seen = {}
    for section in SPLITS:
        for p in (root / section).glob("*"):
            if p.is_dir():
                key = p.name.casefold()
                if key in seen and seen[key] != section:
                    raise ValueError(f"Veri sizintisi: {p.name} birden fazla bolumde.")
                seen[key] = section
    result = []
    for group in sorted((root / split).glob("*")):
        if not group.is_dir():
            continue
        stems = set()
        for p in sorted((group / "images").glob("*")):
            if p.is_file() and p.suffix.lower() in EXTENSIONS:
                if p.stem.casefold() in stems:
                    raise ValueError(f"Ayni dosya govdesi: {p}")
                stems.add(p.stem.casefold())
                mask = group / "masks" / (p.stem + ".png")
                if require_masks and not mask.is_file():
                    raise ValueError(f"Etiket eksik: {p}")
                result.append((p, mask, group.name))
    return result

def load_pair(image_path, mask_path):
    with Image.open(image_path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    with Image.open(mask_path) as m:
        mask = m.convert("L")
    if image.size != mask.size:
        raise ValueError(f"Maske boyutu hatali: {mask_path}")
    values = np.unique(np.asarray(mask))
    if not set(values.tolist()).issubset({0, 255}):
        raise ValueError(f"Maske sadece 0 ve 255 icermeli: {mask_path}")
    return image, mask

def letterbox(image, mask=None, size=416):
    w, h = image.size
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (size - nw) // 2, (size - nh) // 2
    out = Image.new("RGB", (size, size), (114, 114, 114))
    out.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (x, y))
    target = None
    if mask is not None:
        target = Image.new("L", (size, size), 0)
        target.paste(mask.resize((nw, nh), Image.Resampling.NEAREST), (x, y))
    return out, target, (x, y, nw, nh)
