"""Import a prepared train/val/test folder tree without altering original photos."""
import argparse
import hashlib
from pathlib import Path
import json
from PIL import Image, ImageOps
from dataset import SPLITS, EXTENSIONS, group_dir, pairs

def pixel_hash(im):
    return hashlib.sha256(f"{im.width}x{im.height}:".encode()+im.tobytes()).hexdigest()

def read(path):
    with Image.open(path) as im: return ImageOps.exif_transpose(im).convert("RGB")
def import_tree(source,root):
    source,root=Path(source),Path(root)
    if source.resolve()==root.resolve(): raise ValueError("Kaynak ve veri koku farkli olmali.")
    if not any((source/s).is_dir() for s in SPLITS):
        raise ValueError("Kaynakta train/val/test klasorlerinden en az biri bulunmali.")
    known={}
    for split in SPLITS:
        for ip,_,part in pairs(root,split,require_masks=False):
            digest=pixel_hash(read(ip))
            if digest in known and known[digest][:2]!=(split,part):
                raise ValueError("Mevcut veri setinde ayni goruntu birden fazla grup/bolumde.")
            known[digest]=(split,part,ip)
    total=0; skipped=0
    for split in SPLITS:
        for path in sorted((source/split).glob("*")):
            if not path.is_dir(): continue
            group=group_dir(root,split,path.name)
            for pic in sorted(path.glob("*")):
                if not pic.is_file() or pic.suffix.lower() not in EXTENSIONS: continue
                # A group-specific, stationary empty background is not a training photo.
                if pic.stem.casefold()=="background":
                    dest=group/"background.png"
                    if not dest.exists(): read(pic).save(dest)
                    else: print("Background already present:",dest)
                    continue
                im=read(pic); digest=pixel_hash(im); prior=known.get(digest)
                if prior:
                    if prior[:2]!=(split,path.name.lower()):
                        raise ValueError(f"Ayni goruntu farkli fiziksel grup veya bolumde: {pic} / {prior[2]}")
                    skipped+=1; continue
                dest=group/"images"/(digest[:24]+".png")
                im.save(dest); known[digest]=(split,path.name.lower(),dest)
                with (root/"import_manifest.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps({"image":dest.relative_to(root).as_posix(),"split":split,"part":path.name.lower(),
                        "origin":"workshop_photo","pixel_sha256":digest},ensure_ascii=False)+"\n")
                total+=1
    print(f"{total} yeni fotograf, {skipped} ayni grupta once aktarilmis fotograf.")
    return total,skipped

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True); p.add_argument("--root",default="dataset")
    a=p.parse_args(); import_tree(a.source,a.root)
if __name__=="__main__": main()
