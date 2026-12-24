import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget


def _colormap():
    """Dark-to-orange-to-white lookup table, 256 RGB entries."""
    stops = np.array([[0, 20, 20, 24], [80, 70, 40, 90], [150, 200, 80, 30], [210, 255, 165, 0], [255, 255, 245, 200]], dtype=np.float64)
    x = np.arange(256)
    return np.stack([np.interp(x, stops[:, 0], stops[:, k]) for k in (1, 2, 3)], axis=1).astype(np.uint8)


class ME_SpectrogramWidget(QWidget):
    def __init__(self, parent=None, mean=0.0, std=1.0):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.lo, self.hi = mean - 2.0 * std, mean + 2.5 * std
        self.lut = _colormap()
        self.image = None

    def SetLogMel(self, logmel):
        """logmel: (n_mels, n_frames) array; low frequencies end up at the bottom."""
        idx = np.clip((np.asarray(logmel) - self.lo) / (self.hi - self.lo) * 255.0, 0, 255).astype(np.uint8)[::-1]
        rgb = np.ascontiguousarray(self.lut[idx])
        h, w, _ = rgb.shape
        self.image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()   # copy: Qt owns the pixels
        self.update()

    def Clear(self):
        self.image = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        try:                                   # an exception that escapes paintEvent with the painter open aborts Qt
            area = QRectF(0, 0, self.width(), self.height())
            p.fillRect(area, QColor("#282828"))
            if self.image is not None:
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawImage(area, self.image)
                p.setPen(QColor("#ffffff"))
                p.drawText(QRectF(6, 2, 80, 16), Qt.AlignmentFlag.AlignLeft, "8 kHz")
                p.drawText(QRectF(6, self.height() - 18, 80, 16), Qt.AlignmentFlag.AlignLeft, "50 Hz")
                p.drawText(QRectF(self.width() - 86, self.height() - 18, 80, 16), Qt.AlignmentFlag.AlignRight, "now")
        except Exception as e:
            print(f"paint error in {type(self).__name__}: {type(e).__name__}: {e}")
        finally:
            p.end()
