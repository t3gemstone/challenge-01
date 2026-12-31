#!/usr/bin/env bash
# Jüri gibi root ile: (1) garip biçimli ses dosyaları, (2) art arda 5 değerlendirme. ~4 dk.   bash kart_dayaniklilik.sh
cd "$(dirname "$0")"; D="$PWD"
sudo bash -c "cd $D; python3 - <<'PY'
import numpy as np, glob, os, shutil
from scipy.io import wavfile
from scipy.signal import resample_poly
K='/tmp/kenar/ses'; shutil.rmtree('/tmp/kenar', ignore_errors=True)
for s in ('normal','abnormal'): os.makedirs(f'{K}/{s}')
def oku(f):
    sr,x=wavfile.read(f); return sr,x.astype(np.float32)/32768
n=sorted(glob.glob('test-seti/ses/normal/*.wav'))[:6]; a=sorted(glob.glob('test-seti/ses/abnormal/*.wav'))[:6]
def yaz(yol,sr,x,tip='int16'):
    if tip=='int16': x=(np.clip(x,-1,1)*32767).astype(np.int16)
    elif tip=='uint8': x=((np.clip(x,-1,1)+1)*127.5).astype(np.uint8)
    elif tip=='float32': x=x.astype(np.float32)
    wavfile.write(yol,sr,x)
for i,(grup,fl) in enumerate((('normal',n),('abnormal',a))):
    sr,x=oku(fl[0]); x=x if x.ndim==1 else x.mean(1)
    yaz(f'{K}/{grup}/k_kisa.wav',sr,x[:int(.3*sr)])              # 0.3 sn
    yaz(f'{K}/{grup}/k_sessiz.wav',sr,np.zeros(sr*3,np.float32)) # tam sessizlik
    yaz(f'{K}/{grup}/k_uzun.wav',sr,np.tile(x,max(1,60*sr//len(x)+1))[:60*sr])  # 60 sn
    yaz(f'{K}/{grup}/k_44k_stereo.wav',44100,np.stack([resample_poly(x,441,160)]*2,1))
    yaz(f'{K}/{grup}/k_8k.wav',8000,resample_poly(x,1,2))
    yaz(f'{K}/{grup}/k_uint8.wav',sr,x,'uint8')
    yaz(f'{K}/{grup}/k_float32.wav',sr,x,'float32')
    yaz(f'{K}/{grup}/k_buyuk_ses.wav',sr,np.clip(x*8,-1,1))
    yaz(f'{K}/{grup}/k_cok_kisik.wav',sr,x*0.003)
print('uretildi', sum(len(f) for _,_,f in os.walk(K)),'dosya')
PY"
echo "== 1) garip dosyalar (hata olmadan sonuc.json cikmali) =="
sudo bash -c "cd $D; python3 src/degerlendir.py --test-seti /tmp/kenar --sonuc /tmp/kenar_sonuc.json 2>&1 | tail -4; ls -l /tmp/kenar_sonuc.json | wc -l"
echo "== 2) art arda 5 degerlendirme (AUC ve sure sabit olmali) =="
for i in 1 2 3 4 5; do
  sudo bash -c "cd $D; TEST_SETI=test-seti TAKIM_DIZINI=. CIKTI_DIZINI=/tmp/tekrar_$i timeout 300 bash degerlendir.sh >/tmp/tekrar_$i.log 2>&1; echo rc=\$?"
  python3 -c "import json;r=json.load(open('/tmp/tekrar_$i/sonuc.json'));print('kosu $i AUC',r['metrik_degeri'],'ort',r['gecikme_ort_ms'],'ms')" 2>&1 | tail -1
done
