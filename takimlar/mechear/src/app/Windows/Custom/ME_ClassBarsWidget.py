from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget


class ME_ClassBarsWidget(QWidget):
    def __init__(self, parent=None, names=()):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.names = list(names)
        self.values = [0.0] * len(self.names)
        self.active = -1                      # index of the detected class, -1 when nothing is detected

    def SetValues(self, values, active=-1):
        self.values, self.active = [float(v) for v in values], active
        self.update()

    def Clear(self):
        self.SetValues([0.0] * len(self.names))

    def paintEvent(self, event):
        p = QPainter(self)
        try:                                   # an exception that escapes paintEvent with the painter open aborts Qt
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            n = max(1, len(self.names))
            row = self.height() / n
            font = QFont(self.font()); font.setPointSizeF(max(7.0, min(11.0, row * 0.42))); p.setFont(font)
            label_w = min(140.0, self.width() * 0.42)
            bar_w = self.width() - label_w - 44
            for i, (name, v) in enumerate(zip(self.names, self.values)):
                y = i * row
                p.setPen(QColor("#ffffff"))
                p.drawText(QRectF(0, y, label_w - 6, row), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, name)
                track = QRectF(label_w, y + row * 0.22, bar_w, row * 0.56)
                p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor("#282828")); p.drawRoundedRect(track, 4, 4)
                if v > 0.005:
                    p.setBrush(QColor("#32CD32") if i == self.active else QColor("#FFA500"))
                    p.drawRoundedRect(QRectF(track.x(), track.y(), max(3.0, bar_w * min(1.0, v)), track.height()), 4, 4)
                p.setPen(QColor("#ffffff"))
                p.drawText(QRectF(label_w + bar_w + 4, y, 40, row), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"{100 * v:.0f}%")
        except Exception as e:
            print(f"paint error in {type(self).__name__}: {type(e).__name__}: {e}")
        finally:
            p.end()
