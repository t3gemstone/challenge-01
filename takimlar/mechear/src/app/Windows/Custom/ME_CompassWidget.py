import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget


class ME_CompassWidget(QWidget):
    """Top view of the device: 0 degrees is forward (up), angles grow clockwise."""

    def __init__(self, parent=None, mic_angles_deg=()):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(160, 160)
        self.mic_angles = list(mic_angles_deg)
        self.azimuth = None
        self.confidence = 0.0
        self.power_map = None
        self.show_direction = True
        self.show_power_map = True

    def SetDirection(self, azimuth, confidence, power_map=None):
        if azimuth is not None and not math.isfinite(azimuth):
            azimuth = None
        if power_map is not None and not all(math.isfinite(float(v)) for v in power_map):
            power_map = None
        self.azimuth, self.confidence, self.power_map = azimuth, confidence, power_map
        self.update()

    def Clear(self):
        self.azimuth, self.power_map = None, None
        self.update()

    @staticmethod
    def _pt(c, r, deg):
        a = math.radians(deg)
        return QPointF(c.x() + r * math.sin(a), c.y() - r * math.cos(a))

    def paintEvent(self, event):
        p = QPainter(self)
        try:                                   # an exception that escapes paintEvent with the painter open aborts Qt
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            side = min(self.width(), self.height())
            c = QPointF(self.width() / 2, self.height() / 2)
            R = side / 2 - 24

            p.setPen(QPen(QColor("#9a9a9a"), 1)); p.setBrush(QColor("#282828"))
            p.drawEllipse(c, R, R)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#4a4a4a"), 1))
            p.drawEllipse(c, R * 0.66, R * 0.66)

            font = QFont(self.font()); font.setPointSizeF(max(7.0, side / 34)); p.setFont(font)
            for deg in range(0, 360, 30):
                major = deg % 90 == 0
                p.setPen(QPen(QColor("#ffffff" if major else "#9a9a9a"), 2 if major else 1))
                p.drawLine(self._pt(c, R, deg), self._pt(c, R - (10 if major else 5), deg))
                t = self._pt(c, R + 13, deg)
                p.drawText(QRectF(t.x() - 20, t.y() - 9, 40, 18), Qt.AlignmentFlag.AlignCenter, f"{deg}°")

            if self.show_power_map and self.power_map is not None and len(self.power_map) > 2:
                lo, hi = float(min(self.power_map)), float(max(self.power_map))
                span = (hi - lo) or 1.0
                n = len(self.power_map)
                poly = QPolygonF([self._pt(c, R * (0.34 + 0.6 * (float(v) - lo) / span), 360.0 * k / n) for k, v in enumerate(self.power_map)])
                p.setPen(QPen(QColor(255, 165, 0, 150), 1)); p.setBrush(QColor(255, 165, 0, 45))
                p.drawPolygon(poly)

            # device body and microphones
            p.setPen(QPen(QColor("#ffffff"), 1)); p.setBrush(QColor("#5d5d5d"))
            p.drawEllipse(c, R * 0.3, R * 0.3)
            p.setBrush(QColor("#b9a3e3"))
            for deg in self.mic_angles:
                p.drawEllipse(self._pt(c, R * 0.3, deg), 3.5, 3.5)
            p.setPen(QColor("#ffffff"))
            p.drawText(QRectF(c.x() - 30, c.y() - R * 0.3 + 6, 60, 16), Qt.AlignmentFlag.AlignCenter, "FWD")

            if self.show_direction and self.azimuth is not None:
                color = QColor("#32CD32") if self.confidence >= 0.5 else QColor("#FFA500")
                tip, base = self._pt(c, R - 14, self.azimuth), self._pt(c, R * 0.34, self.azimuth)
                p.setPen(QPen(color, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)); p.drawLine(base, tip)
                p.setPen(Qt.PenStyle.NoPen); p.setBrush(color)
                p.drawPolygon(QPolygonF([self._pt(c, R - 2, self.azimuth), self._pt(c, R - 22, self.azimuth - 6), self._pt(c, R - 22, self.azimuth + 6)]))
                big = QFont(font); big.setBold(True); big.setPointSizeF(max(9.0, side / 22)); p.setFont(big)
                p.setPen(QColor("#ffffff"))
                p.drawText(QRectF(c.x() - 40, c.y() - 4, 80, 26), Qt.AlignmentFlag.AlignCenter, f"{round(self.azimuth) % 360}°")
        except Exception as e:
            print(f"paint error in {type(self).__name__}: {type(e).__name__}: {e}")
        finally:
            p.end()
