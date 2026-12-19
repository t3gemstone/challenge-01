"""SHS-VisNav — T3-GEM-O1 (TI AM67A) TIDL INT8 XFeat + Homografi + Guven Kapisi + 2B Kalman cekirdegi.

- Model: model/xfeat_tidl_256.onnx (57/58 dugum C7x+MMA TIDL, 1 Sigmoid CPU)
- Artifacts: model/artifacts_xfeat_int8/ (x86 edgeai-tidl-tools 11_00_06_00 ile derlenmis)
- Hiz: Gercek T3-GEM-O1 kartta saf NPU ~4.62 ms (~216 FPS, CPU'ya gore ~14x hizlanma)
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

XFEAT_MODEL_ADI = "xfeat_tidl_256.onnx"
XFEAT_ARTIFACTS_ADI = "artifacts_xfeat_int8"


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(np.asarray(lat2, dtype=np.float64) - np.asarray(lat1, dtype=np.float64))
    dl = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def preprocess_xfeat_fast(bgr_or_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hizli CPU on-isleme (<2 ms Cortex-A53): gri 256x256 -> InstanceNorm + 8x8 pixel unshuffle."""
    if bgr_or_gray.ndim == 3:
        if bgr_or_gray.shape[:2] != (256, 256):
            bgr_or_gray = cv2.resize(bgr_or_gray, (256, 256), interpolation=cv2.INTER_AREA)
        gray_u8 = cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray_u8 = bgr_or_gray if bgr_or_gray.shape == (256, 256) else cv2.resize(
            bgr_or_gray, (256, 256), interpolation=cv2.INTER_AREA
        )

    gray = gray_u8.astype(np.float32) * (1.0 / 255.0)
    mean = float(gray.mean())
    var = float(gray.var())
    x_norm_2d = (gray - mean) * (1.0 / math.sqrt(var + 1e-5))
    x_norm = x_norm_2d[None, None, :, :].astype(np.float32)
    x_unfold = (
        x_norm.reshape(1, 1, 32, 8, 32, 8)
        .transpose(0, 1, 3, 5, 2, 4)
        .reshape(1, 64, 32, 32)
        .astype(np.float32)
    )
    return x_norm, x_unfold


def xfeat_oturum_olustur(model_dizini: str | Path, saglayici: str = "otomatik"):
    """(ort.InferenceSession, saglayici_adi) dondurur."""
    import onnxruntime as ort

    mdir = Path(model_dizini)
    onnx_yolu = mdir / XFEAT_MODEL_ADI
    if not onnx_yolu.is_file():
        raise FileNotFoundError(f"XFeat ONNX bulunamadi: {onnx_yolu}")

    artifacts = mdir / XFEAT_ARTIFACTS_ADI
    mevcut = ort.get_available_providers()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1

    tidl_var = (
        "TIDLExecutionProvider" in mevcut
        and artifacts.is_dir()
        and (artifacts / "subgraph_0_tidl_net.bin").is_file()
    )
    if saglayici == "tidl" and not tidl_var:
        raise RuntimeError(f"TIDL istendi ama kullanilamiyor (saglayicilar={mevcut}, artifacts={artifacts})")
    if saglayici in ("otomatik", "tidl") and tidl_var:
        opts = {"artifacts_folder": str(artifacts), "debug_level": 0}
        sess = ort.InferenceSession(
            str(onnx_yolu),
            sess_options=so,
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[opts, {}],
        )
        return sess, "TIDLExecutionProvider"

    sess = ort.InferenceSession(str(onnx_yolu), sess_options=so, providers=["CPUExecutionProvider"])
    return sess, "CPUExecutionProvider"


class XFeatCikarici:
    """TIDL/CPU uzerinde XFeat anahtar nokta + L2-normlu 64B tanimlayici cikarici."""

    def __init__(self, sess, top_k: int = 512, nms_k: int = 3, skor_esigi: float = 0.04):
        self.sess = sess
        self.top_k = top_k
        self.nms_kernel = np.ones((nms_k, nms_k), np.uint8)
        self.skor_esigi = skor_esigi

    def cikar(self, bgr_256: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """(pts (N,2) [x,y] float32, descs (N,64) float32, npu_ms) dondurur."""
        x_norm, x_unfold = preprocess_xfeat_fast(bgr_256)
        t0 = time.perf_counter()
        feats, kpts_logits, _ = self.sess.run(None, {"x_norm": x_norm, "x_unfold": x_unfold})
        npu_ms = (time.perf_counter() - t0) * 1000.0

        kl = kpts_logits[0]
        kl = kl - kl.max(axis=0, keepdims=True)
        ex = np.exp(kl)
        probs = ex[:64] / (ex.sum(axis=0, keepdims=True) + 1e-8)
        scores = probs.reshape(8, 8, 32, 32).transpose(2, 0, 3, 1).reshape(256, 256)

        dil = cv2.dilate(scores, self.nms_kernel)
        mask = (scores == dil) & (scores > self.skor_esigi)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32), npu_ms

        sc = scores[ys, xs]
        if len(sc) > self.top_k:
            idx = np.argpartition(sc, -self.top_k)[-self.top_k:]
            xs, ys = xs[idx], ys[idx]

        fmap = feats[0]
        gx = np.clip(xs * 0.125, 0.0, 30.9999)
        gy = np.clip(ys * 0.125, 0.0, 30.9999)
        x0, y0 = gx.astype(np.int32), gy.astype(np.int32)
        dx, dy = (gx - x0)[None, :], (gy - y0)[None, :]
        descs = (
            fmap[:, y0, x0] * (1.0 - dx) * (1.0 - dy)
            + fmap[:, y0, x0 + 1] * dx * (1.0 - dy)
            + fmap[:, y0 + 1, x0] * (1.0 - dx) * dy
            + fmap[:, y0 + 1, x0 + 1] * dx * dy
        ).T.astype(np.float32)
        descs /= np.linalg.norm(descs, axis=1, keepdims=True) + 1e-8
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        return pts, descs, npu_ms


def hizli_mnn(
    q_pts: np.ndarray,
    q_des: np.ndarray,
    d_pts: np.ndarray,
    d_des: np.ndarray,
    cos_esigi: float = 0.76,
):
    """Karsilikli en yakin eslesme (Mutual Nearest Neighbor)."""
    if len(q_pts) < 12 or len(d_pts) < 12:
        return None, None, 0
    sim = q_des @ d_des.T
    i2j = np.argmax(sim, axis=1)
    j2i = np.argmax(sim, axis=0)
    idx = np.arange(len(q_pts))
    mutual = (j2i[i2j] == idx) & (sim[idx, i2j] > cos_esigi)
    cnt = int(mutual.sum())
    if cnt < 10:
        return None, None, cnt
    return q_pts[mutual], d_pts[i2j[mutual]], cnt


def eslestir_ve_konumla(
    q_rotlar: list[tuple[float, np.ndarray, np.ndarray]],
    adaylar: list[dict],
    cos_esigi: float = 0.76,
    ransac_top_k: int = 6,
    kaba_k: int = 0,
) -> dict:
    """2 asamali arama: hizli MNN on-eleme -> en iyi adaylara RANSAC homografi -> merkez yansitma.

    kaba_k > 0 ise (genis alan aramasi): once ilk kaba_k anahtar nokta ile 4x hizli on-eleme yapar,
    ardindan en iyi 12 adaya tam anahtar nokta ile MNN + RANSAC uygular.
    """
    if kaba_k > 0 and len(adaylar) > 16:
        kaba = []
        for c in adaylar:
            dp_k, dd_k = c["pts"][:kaba_k], c["des"][:kaba_k]
            en_iyi_c = 0
            for aci, qp, qd in q_rotlar:
                _, _, cnt = hizli_mnn(qp[:kaba_k], qd[:kaba_k], dp_k, dd_k, cos_esigi=cos_esigi)
                if cnt > en_iyi_c:
                    en_iyi_c = cnt
            if en_iyi_c >= 6:
                kaba.append((en_iyi_c, c))
        kaba.sort(key=lambda t: t[0], reverse=True)
        adaylar = [c for _, c in kaba[:12]] if kaba else adaylar[:12]

    scored = []
    for c in adaylar:
        for aci, qp, qd in q_rotlar:
            mq, md, cnt = hizli_mnn(qp, qd, c["pts"], c["des"], cos_esigi=cos_esigi)
            if cnt >= 12:
                scored.append((cnt, aci, c, mq, md))
    scored.sort(key=lambda t: t[0], reverse=True)

    en_iyi = {"inlier": 0, "lat": None, "lon": None, "aci": 0.0, "karo_lat": None, "karo_lon": None}
    for _, aci, c, mq, md in scored[:ransac_top_k]:
        H, mask = cv2.findHomography(mq, md, cv2.RANSAC, 5.0)
        if H is None or mask is None:
            continue
        inl = int(mask.sum())
        if inl > en_iyi["inlier"]:
            merkez = np.array([[[128.0, 128.0]]], dtype=np.float32)
            proj = cv2.perspectiveTransform(merkez, H)[0, 0]
            if -64.0 <= proj[0] <= 320.0 and -64.0 <= proj[1] <= 320.0:
                mpp = c["scale_m"] / 256.0
                dx_m = (float(proj[0]) - 128.0) * mpp
                dy_m = (128.0 - float(proj[1])) * mpp
                lat = c["lat"] + dy_m / 111320.0
                lon = c["lon"] + dx_m / (111320.0 * math.cos(math.radians(c["lat"])))
                en_iyi = {
                    "inlier": inl,
                    "lat": lat,
                    "lon": lon,
                    "aci": aci,
                    "karo_lat": c["lat"],
                    "karo_lon": c["lon"],
                }
    return en_iyi


class KalmanTakip2B:
    """Yerel metre uzayinda sabit-hiz 2B Kalman filtresi (kilitler arasi konum takibi)."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0 = lat0
        self.lon0 = lon0
        self.cos_lat = math.cos(math.radians(lat0))
        self.x = np.zeros(4, dtype=np.float64)  # [east_m, north_m, ve, vn]
        self.P = np.diag([150.0 ** 2, 150.0 ** 2, 20.0 ** 2, 20.0 ** 2])
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.kilitli_basladi = False

    def latlon_to_en(self, lat: float, lon: float) -> tuple[float, float]:
        e = (lon - self.lon0) * 111320.0 * self.cos_lat
        n = (lat - self.lat0) * 111320.0
        return e, n

    def en_to_latlon(self, e: float, n: float) -> tuple[float, float]:
        lat = self.lat0 + n / 111320.0
        lon = self.lon0 + e / (111320.0 * self.cos_lat)
        return lat, lon

    def tahmin(self, dt: float = 1.0) -> tuple[float, float]:
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        Q = np.diag([(6.0 * dt) ** 2, (6.0 * dt) ** 2, (5.0 * dt) ** 2, (5.0 * dt) ** 2])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.en_to_latlon(self.x[0], self.x[1])

    def guncelle(self, lat: float, lon: float, inlier: int, maks_sicrama_m: float = 95.0) -> tuple[float, float]:
        e, n = self.latlon_to_en(lat, lon)
        z = np.array([e, n], dtype=np.float64)
        if not self.kilitli_basladi:
            self.x = np.array([e, n, 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([20.0 ** 2, 20.0 ** 2, 15.0 ** 2, 15.0 ** 2])
            self.kilitli_basladi = True
            return self.en_to_latlon(self.x[0], self.x[1])

        dist = math.hypot(e - self.x[0], n - self.x[1])
        if dist < maks_sicrama_m or inlier >= 35:
            sigma = max(5.0, 35.0 - float(inlier))
            R = np.eye(2) * (sigma ** 2)
            y = z - self.H @ self.x
            S = self.H @ self.P @ self.H.T + R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.en_to_latlon(self.x[0], self.x[1])
