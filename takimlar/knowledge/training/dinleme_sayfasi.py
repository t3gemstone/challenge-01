"""Dinleme CSV'si için çevrimdışı inceleme sayfası. Paket dışında, aday klasörünün yanına yazar."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import quote


def olustur(dizin, liste, hedef):
    if dizin.resolve().parent != hedef.resolve().parent:
        raise SystemExit("HTML dosyasını aday dizinin yanına yazın")
    with liste.open(encoding="utf-8-sig", newline="") as f:
        tablo = csv.DictReader(f)
        alanlar = tablo.fieldnames
        satirlar = list(tablo)
    if not satirlar or len({s["dosya"] for s in satirlar}) != len(satirlar):
        raise SystemExit("Boş liste veya tekrarlanan dosya")
    for r in satirlar:
        p = dizin / "ornekler" / r["dosya"]
        if (not p.resolve().is_relative_to((dizin / "ornekler").resolve())
                or hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]):
            raise SystemExit(f"Klip değişmiş: {p.name}")
        r["url"] = quote(f"{dizin.name}/ornekler/{r['dosya']}")
    veri = json.dumps([alanlar, satirlar], ensure_ascii=False).replace("<", "\\u003c")
    sayfa = SAYFA.replace("%%VERI%%", veri).replace("%%ID%%", hashlib.sha256(veri.encode()).hexdigest())
    with hedef.open("x", encoding="utf-8") as f:
        f.write(sayfa)


SAYFA = r"""<!doctype html>
<html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>KnowlEdge · Ses incelemesi</title>
<style>
body{background:#f4f5f0;color:#192e2a;margin:7vh auto;padding:0 5vw;max-width:760px;font:17px/1.5 system-ui}
h1{font-size:clamp(27px,5vw,40px);letter-spacing:-1px;margin:.3em 0}
small{font-weight:700;color:#34675c;letter-spacing:1px}
article{background:white;padding:5%;border-radius:18px;border:1px solid #d9e0db}
audio,progress,input{width:100%;margin:12px 0;accent-color:#17695b}
button,input{font:inherit;padding:10px 15px;box-sizing:border-box;border-radius:9px;border:1px solid #b4c2bf}
button{background:#fff;cursor:pointer;color:inherit;margin:4px 2px}
#ok,#export{color:white;background:#146554}#no{color:#a13623}
button:disabled{opacity:.4;cursor:default}strong{overflow-wrap:anywhere}
footer{font-size:14px;color:#455b58;margin-top:20px}
</style>
<small>KNOWLEDGE / YAYIN ÖNCESİ</small><h1>Ses kayıtlarını incele</h1>
<p id="say"></p><progress id="bar"></progress>
<article><strong id="ad"></strong><p id="detay"></p><audio controls preload="metadata" id="ses"></audio>
<label>İzin kanıtı veya ret gerekçesi<input id="not" placeholder="Kaynak bağlantısı veya belge kimliği"></label>
<button id="ok" disabled>Dinledim, kabul et</button><button id="no">Reddet</button><button id="bekle">Beklet</button>
</article>
<p><button id="geri">← Önceki</button><button id="ileri">Sonraki →</button><button id="bos">İlk bekleyen</button>
<button id="export">Kararları CSV indir</button></p>
<footer>Her klibi baştan sona dinle. Konuşma, kişisel bilgi veya belirsiz izin varsa reddet.
Kabul için kesintisiz dinleme ve kanıt gerekir. Sekmeyi kapatmadan CSV indir.
Sesler cihazda kalır.</footer>
<script>
const [fields,rows]=%%VERI%%, key='ke-%%ID%%', el=id=>document.getElementById(id), a=el('ses');
let i=0,atlandi=false;
try{let kayit=JSON.parse(localStorage.getItem(key)||'[]');kayit.forEach((r,j)=>{
 if(rows[j] && r[0]===rows[j].sha256) [rows[j].karar,rows[j].dinlendi,rows[j].kanit]=r.slice(1)
})}catch{}
function goster(n){
 i=(n+rows.length)%rows.length;const r=rows[i],done=rows.filter(x=>x.karar).length;
 el('say').textContent=(i+1)+' / '+rows.length+'   ·   '+done+' karar   ·   '+(rows.length-done)+' bekleyen';
 el('bar').max=rows.length;el('bar').value=done;
 el('ad').textContent=r.dosya;
 el('detay').textContent=[r.kaynak,r.kayit,r.baslangic_sn+' s',r.karar||'Bekliyor'].join(' · ');
 el('not').value=r.kanit;a.src=r.url;atlandi=false;el('ok').disabled=true;
}
a.onseeking=()=>{atlandi=true;el('ok').disabled=true};
a.onended=()=>{el('ok').disabled=atlandi||a.played.length!==1||a.played.start(0)>.1||a.played.end(0)<a.duration-.1};
function sec(karar){
 let kanit=el('not').value.trim();if(karar==='kabul'&&!kanit){el('not').focus();return}
 Object.assign(rows[i],{karar,kanit,dinlendi:el('ok').disabled?'':'evet'});
 try{localStorage.setItem(key,JSON.stringify(rows.map(r=>[r.sha256,r.karar,r.dinlendi,r.kanit])))}catch{}
 goster(i+1)
}
el('ok').onclick=()=>sec('kabul');el('no').onclick=()=>sec('ret');el('bekle').onclick=()=>sec('');
el('geri').onclick=()=>goster(i-1);el('ileri').onclick=()=>goster(i+1);
el('bos').onclick=()=>{const n=rows.findIndex(r=>!r.karar);if(n>=0)goster(n)};
el('export').onclick=()=>{
 const csv=[fields,...rows.map(r=>fields.map(k=>r[k]))].map(cols=>cols.map(x=>'"'+String(x).replaceAll('"','""')+'"').join(',')).join('\r\n');
 const link=document.createElement('a');link.href=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));
 link.download='kararlar.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000)
};goster(0)
</script></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("aday", type=Path)
    ap.add_argument("inceleme", type=Path)
    ap.add_argument("hedef", type=Path)
    a = ap.parse_args()
    olustur(a.aday, a.inceleme, a.hedef)
