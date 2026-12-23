"""Foreground proposal for a fixed-camera image and an empty reference frame."""
from pathlib import Path
import os
import cv2
import numpy as np
import onnxruntime as ort

WIDTH, HEIGHT = 192, 144
SMALL = (24,18)


def surface_basis(width,height):
    y,x=np.meshgrid(np.linspace(-1,1,height),np.linspace(-1,1,width),indexing="ij")
    return np.column_stack([v.ravel() for v in (np.ones_like(x),x,y,x*x,x*y,y*y)])


FULL_BASIS=surface_basis(WIDTH,HEIGHT)
SMALL_BASIS=surface_basis(*SMALL)
INITIAL_FIT=np.linalg.pinv(SMALL_BASIS)


def prepare(frame, background):
    size=(WIDTH,HEIGHT)
    colour=cv2.resize(frame,size,interpolation=cv2.INTER_AREA).astype(np.float32)/255
    reference=cv2.resize(background,size,interpolation=cv2.INTER_AREA).astype(np.float32)/255
    delta=colour-reference
    low=cv2.resize(delta,SMALL,interpolation=cv2.INTER_AREA).reshape(-1,3)
    fit=INITIAL_FIT@low
    for _ in range(2):
        residual=np.max(np.abs(low-SMALL_BASIS@fit),axis=1)
        keep=residual<=max(.022,np.quantile(residual,.70))
        fit=np.linalg.lstsq(SMALL_BASIS[keep],low[keep],rcond=None)[0]
    delta-=np.float32(FULL_BASIS@fit).reshape(HEIGHT,WIDTH,3)
    return np.ascontiguousarray(np.concatenate((colour, np.clip(delta*2,-1,1)),axis=2)
                                .transpose(2,0,1)[None],dtype=np.float32)


class Segmenter:
    def __init__(self, model: Path):
        from hassas import EdgeNet
        self.edge=EdgeNet(Path(model).with_name("kenar.onnx"))
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        self.backend="ONNX CPU"
        providers=["CPUExecutionProvider"]
        folder=os.environ.get("GEMMETRIC_TIDL")
        if folder:
            # TIDL 11.0 requires intermediate tensor shapes; keep the CPU ONNX unchanged.
            if Path(model).name == "nesne-maske.onnx":
                model = Path(model).with_name("nesne-maske-tidl.onnx")
            if not Path(model).is_file():
                raise RuntimeError("TIDL için boyut bilgileri eklenmiş ONNX dosyası eksik.")
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("TIDL sağlayıcısı yok. SDK ortamını kontrol edin.")
            if not list(Path(folder).glob("*tidl_net*.bin")):
                raise RuntimeError("Bu maske ağı için derlenmiş TIDL çıktıları eksik.")
            options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            tools_path=os.environ.get("TIDL_TOOLS_PATH", "") if os.uname().machine == "x86_64" else ""
            providers.insert(0,("TIDLExecutionProvider",{"tidl_tools_path":tools_path,
                                 "artifacts_folder":str(Path(folder).resolve()),
                                 "debug_level":os.environ.get("GEMMETRIC_TIDL_DEBUG", "1")}))
            self.backend="TIDL EP + CPU (katman dağılımını logdan kontrol edin)"
        self.session=ort.InferenceSession(str(model),sess_options=options,providers=providers)
        if folder and "TIDLExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("TIDL başlatılamadı, CPU'ya sessiz geçiş reddedildi.")
        if folder:
            self.session.disable_fallback()

    def logits(self, frame, background):
        return self.session.run(None,{"image":prepare(frame,background)})[0][0,0]

    def candidates(self, frame, background):
        score=self.logits(frame,background)
        height,width=frame.shape[:2]
        mask=np.uint8(cv2.resize(score,(width,height),interpolation=cv2.INTER_LINEAR)>.7)*255
        outlines,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        limit=max(40,380*min(width/1280,height/960)**2)
        return [p for p in outlines if cv2.contourArea(p)>=limit]
