"""Kalibre alan, isteğe bağlı saha kaydı ve aynı duruşun tekrarı."""
from tempfile import TemporaryDirectory
from pathlib import Path
import os
import json
import numpy as np
from saha import alanda, SahaKaydi
from olc import a4_transform

def check():
    matrix=a4_transform([[60,40],[560,41],[562,395],[65,396]])
    part={"center":(300,210),"outer_mm":np.float32(37)}
    assert alanda([{"center":(40,467)},part,{"center":(598,211)}],matrix)==[part]
    image=np.full((480,640,3),120,np.uint8)
    with TemporaryDirectory() as d:
        root=Path(d)
        store=SahaKaydi(root)
        def feed(n=7,parts=(part,)):
            store.capture(dict(samples=n,parts=parts),image,image+1,image+2,matrix)
        feed()
        assert not list(root.glob('*.npz'))
        flag=root/'aktif'
        flag.touch()
        feed(6)
        assert not list(root.glob('*.npz'))
        feed()
        feed()
        files=list(root.glob('*.npz'))
        assert len(files)==1
        with np.load(files[0],allow_pickle=False) as sample:
            assert np.array_equal(sample['matrix'],matrix)
            assert np.array_equal(sample['image'],image)
            assert json.loads(str(sample['parts']))[0]['outer_mm']==37
        feed(parts=[])
        feed()
        os.utime(flag,(1,1))
        feed(parts=[])
        feed()
        assert len(list(root.glob('*.npz')))==2
    print("Saha kontrolü geçti")

if __name__=='__main__':
    check()
