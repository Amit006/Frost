"""Floating, always-on-top Siri-style status orb for Frost.

Reflects idle/listening/thinking/speaking state from ui.overlay_state,
polled on a timer so no cross-thread Qt calls are needed.
"""
import math
import sys

from PySide6.QtCore import Qt, QTimer, QRectF
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QRadialGradient
from PySide6.QtWidgets import QApplication, QWidget

from ui.overlay_state import get_state

_SIZE = 110
_MARGIN = 30
_TICK_MS = 33

_STATE_COLORS = {
    "idle": QColor(110, 140, 170),
    "listening": QColor(80, 220, 200),
    "thinking": QColor(190, 130, 240),
    "speaking": QColor(250, 200, 90),
}


class OrbWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.resize(_SIZE, _SIZE)
        self._place_bottom_right()

        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(_TICK_MS)

    def _place_bottom_right(self):
        # Amit's laptop panel is the high-refresh-rate screen (240Hz) vs. his
        # external monitor (50Hz) — that's a more reliable way to find it
        # than trusting Windows' "primary" flag, which points at the
        # external monitor in his setup.
        laptop_screen = max(QGuiApplication.screens(), key=lambda s: s.refreshRate())
        screen = laptop_screen.availableGeometry()
        x = screen.right() - _SIZE - _MARGIN
        y = screen.bottom() - _SIZE - _MARGIN
        self.move(x, y)

    def _tick(self):
        self._phase += 1
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        state = get_state()
        color = _STATE_COLORS.get(state, _STATE_COLORS["idle"])
        center = QRectF(0, 0, _SIZE, _SIZE).center()

        if state == "idle":
            self._paint_breathing(painter, center, color)
        elif state == "listening":
            self._paint_rings(painter, center, color, speed=1.0)
        elif state == "speaking":
            self._paint_rings(painter, center, color, speed=1.8)
        elif state == "thinking":
            self._paint_orbit(painter, center, color)

        self._paint_core(painter, center, color)

    def _paint_core(self, painter, center, color):
        radius = 16 + 3 * math.sin(self._phase * 0.08)
        gradient = QRadialGradient(center, radius * 2)
        c1 = QColor(color)
        c1.setAlpha(220)
        c2 = QColor(color)
        c2.setAlpha(0)
        gradient.setColorAt(0.0, c1)
        gradient.setColorAt(1.0, c2)
        painter.setBrush(gradient)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(center, radius * 2, radius * 2)

    def _paint_breathing(self, painter, center, color):
        radius = 22 + 4 * math.sin(self._phase * 0.03)
        c = QColor(color)
        c.setAlpha(60)
        painter.setBrush(c)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(center, radius, radius)

    def _paint_rings(self, painter, center, color, speed):
        painter.setPen(Qt.NoPen)
        for i in range(3):
            t = ((self._phase * speed * 0.02) + i / 3) % 1.0
            radius = 18 + t * 32
            alpha = max(0, int(140 * (1 - t)))
            c = QColor(color)
            c.setAlpha(alpha)
            painter.setBrush(c)
            painter.drawEllipse(center, radius, radius)

    def _paint_orbit(self, painter, center, color):
        painter.setPen(Qt.NoPen)
        for i in range(3):
            angle = self._phase * 0.08 + i * (2 * math.pi / 3)
            dx = 26 * math.cos(angle)
            dy = 26 * math.sin(angle)
            dot_center = QRectF(center.x() + dx - 5, center.y() + dy - 5, 10, 10)
            c = QColor(color)
            c.setAlpha(200)
            painter.setBrush(c)
            painter.drawEllipse(dot_center)


def run_overlay():
    app = QApplication.instance() or QApplication(sys.argv)
    widget = OrbWidget()
    widget.show()

    # Keeps a Qt timer firing regularly so Python's own signal handling
    # (Ctrl+C) can still interrupt the Qt event loop.
    safety = QTimer()
    safety.timeout.connect(lambda: None)
    safety.start(200)

    app.exec()


if __name__ == "__main__":
    run_overlay()
