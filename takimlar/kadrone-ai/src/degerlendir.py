"""Donanımdan bağımsız, çevrimdışı jüri değerlendirmesi."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np

from olc import measure, read, a4_transform, project, measurement_fields
from auto_a4 import detect
from ai_maske import Segmenter
ROOT=Path(__file__).resolve().parents[1]


def metrics(rows):
    errors=[v for row in rows for v in row['errors']]
    holes=[v for row in rows for v in row['hole_errors']]
    good=sum(row['good'] for row in rows)
    hits=sum(row['hits'] for row in rows)
    nt=sum(row['nt'] for row in rows)
    npred=sum(row['npred'] for row in rows)
    return dict(f1_1mm=2*good/max(1,nt+npred),f1_tespit=2*hits/max(1,nt+npred),
                adet_dogru=sum(row['nt']==row['npred'] for row in rows)/len(rows),
                dogru_olcum=good,eslesen=hits,hedef=nt,tahmin=npred,
                dis_mae_mm=float(np.mean(errors)) if errors else -1.,
                dis_p95_mm=float(np.percentile(errors,95)) if errors else -1.,
                delik_mae_mm=float(np.mean(holes)) if holes else -1.,
                delik_eslesen=len(holes),delik_hedef=sum(r['nhole'] for r in rows),
                delik_tahmin=sum(r['phole'] for r in rows))


def score(gt,ps,H):
    # Sınıf ve konum eşlemesi ölçüleri görmeden tamamlanır.
    pairs=[]
    for i,t in enumerate(gt):
        for j,p in enumerate(ps):
            if t['kind']!=p['kind']:
                continue
            a,b=project([t['center'],p['center']],H)
            dist=float(np.linalg.norm(a-b))
            if dist<=5:
                pairs.append((dist,i,j))
    used=set()
    taken=set()
    errors=[]
    holes=[]
    good=0
    for _,i,j in sorted(pairs):
        if i in used or j in taken:continue
        used.add(i)
        taken.add(j)
        t,p=gt[i],ps[j]
        dims=p.get('span_mm') if p['kind']=='rectangle' else [p['outer_mm']]
        e=np.abs(np.sort(dims)-np.sort(t['dims']))
        errors.extend(e.tolist())
        hole_ok=(p.get('hole_mm') is None)==(t['hole'] is None)
        if hole_ok and t['hole'] is not None:
            holes.append(abs(t['hole']-p['hole_mm']))
            hole_ok=holes[-1]<=1.
        good+=int(e.max()<=1. and hole_ok)
    return dict(nt=len(gt),npred=len(ps),hits=len(used),good=good,errors=errors,hole_errors=holes,
                nhole=sum(t['hole'] is not None for t in gt),phole=sum(p.get('hole_mm') is not None for p in ps))


def run(folder,out,model,classic=False,mask_only=False):
    cv2.setNumThreads(2)
    ai=None if classic else Segmenter(model)
    if mask_only and ai is not None:ai.edge=None
    out.mkdir(exist_ok=True,parents=True)
    refs={}
    for i in range(4):
        paper=read(folder/f'referans/a4-{i}.png')
        refs[i]=(read(folder/f'referans/masa-{i}.png'),a4_transform(detect(paper)))
    inputs=sorted((folder/'girdi').glob('*.png'))
    if len(inputs)!=120 or {p.stem for p in inputs}!={p.stem for p in (folder/'hedef').glob('*.json')}:
        raise ValueError("120 girdi ve karşılık gelen 120 etiket bekleniyor. Aktarımı kontrol edin.")
    rows=[]
    times=[]
    for f in inputs:
        frame=read(f)
        bg,H=refs[int(f.stem)%4]
        started=time.perf_counter()
        parts=measure(frame,bg,H,ai)
        times.append(1000*(time.perf_counter()-started))
        targets=json.loads((folder/'hedef'/(f.stem+'.json')).read_text(encoding='utf8'))
        if targets["ref"]!=int(f.stem)%4:
            raise ValueError("Referans ve etiket uyuşmadı")
        rows.append(dict(id=f.stem,group=targets['group'],**score(targets['parts'],parts,H),
                         parts=[measurement_fields(p) for p in parts]))
    if not rows:raise ValueError('Test seti boş')
    stats=metrics(rows)
    groups={k:metrics([r for r in rows if r['group']==k]) for k in sorted(set(r['group'] for r in rows))}
    result=dict(metrik_adi='Sentetik olcum F1 @ 1 mm',metrik_degeri=stats.pop('f1_1mm'),
                ornek_sayisi=len(rows),gecikme_ort_ms=float(np.mean(times)),
                gecikme_p95_ms=float(np.percentile(times,95)),fps=1000/float(np.mean(times)),ek_metrikler=stats)
    for name,value in [('sonuc',result),('gruplar',groups),('tahminler',rows)]:
        (out/(name+'.json')).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test-seti',type=Path,default=ROOT/'test-seti')
    p.add_argument('--cikti',type=Path,default=ROOT/'yerel-sonuc')
    p.add_argument('--model',type=Path,default=ROOT/'model/nesne-maske.onnx')
    p.add_argument('--klasik',action='store_true')
    p.add_argument("--yalniz-maske",action="store_true")
    args=p.parse_args()
    run(args.test_seti,args.cikti,args.model,args.klasik,args.yalniz_maske)
