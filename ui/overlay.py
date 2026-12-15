"""Floating, always-on-top Siri-style status orb for Frost.

Reflects idle/listening/thinking/speaking state from ui.overlay_state,
polled on a timer so no cross-thread Qt calls are needed.
"""
import math
import sys

from PySide6.QtCore import Qt, QTimer, QRectF
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QRadialGradient
from PySide6.QtWidgets import QApplication, QWidget

from ui.overlay_layout import bottom_right_position, choose_smaller_screen
from ui.overlay_state import get_state

_SIZE = 136
_MARGIN = 30
_TICK_MS = 33

_STATE_COLORS = {
    "idle": QColor(110, 140, 170),
    "listening": QColor(80, 220, 200),
    "thinking": QColor(190, 130, 240),
    "speaking": QColor(250, 200, 90),
}

_STATE_TOOLTIPS = {
    "idle": "Frost is idle",
    "listening": "Frost is listening",
    "thinking": "Frost is thinking",
    "speaking": "Frost is speaking",
}


class OrbWidget(QWidget):
    def __init__(self):
        super().__init__()
        self._hovered = False
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.resize(_SIZE, _SIZE)
        self._place_bottom_right()

        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(_TICK_MS)

    def _place_bottom_right(self):
        screen = choose_smaller_screen(QGuiApplication.screens())
        if screen is None:
            return
        x, y = bottom_right_position(screen, _SIZE, _SIZE, _MARGIN)
        self.move(x, y)

    def _tick(self):
        self._phase += 1
        state = get_state()
        self.setToolTip(_STATE_TOOLTIPS.get(state, _STATE_TOOLTIPS["idle"]))
        self.update()

    def enterEvent(self, event):
        self._hovered = True
        self.setCursor(Qt.PointingHandCursor)
        self.update()

    def leaveEvent(self, event):
        self._hovered = False
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        state = get_state()
        color = _STATE_COLORS.get(state, _STATE_COLORS["idle"])
        center = QRectF(0, 0, _SIZE, _SIZE).center()

        if self._hovered:
            hover = QColor(color)
            hover.setAlpha(90)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(hover)
            painter.drawEllipse(center, 58, 58)

        if state == "idle":
            self._paint_idle(painter, center, color)
        elif state == "listening":
            self._paint_listening(painter, center, color)
        elif state == "speaking":
            self._paint_speaking(painter, center, color)
        elif state == "thinking":
            self._paint_thinking(painter, center, color)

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

    def _paint_idle(self, painter, center, color):
        radius = 24 + 4 * math.sin(self._phase * 0.03)
        glow = QColor(color)
        glow.setAlpha(70)
        painter.setBrush(glow)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(center, radius, radius)
        painter.setBrush(color)
        painter.drawEllipse(QRectF(center.x() - 7, center.y() - 7, 14, 14))

    def _paint_listening(self, painter, center, color):
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        for i in range(5):
            height = 10 + 18 * abs(math.sin(self._phase * 0.12 + i * 0.7))
            x = center.x() - 24 + i * 12
            painter.drawRoundedRect(
                QRectF(x - 3, center.y() - height / 2, 6, height),
                3,
                3,
            )
        for i in range(3):
            progress = ((self._phase * 0.02) + i / 3) % 1.0
            radius = 24 + progress * 36
            ring = QColor(color)
            ring.setAlpha(max(0, int(100 * (1 - progress))))
            painter.setBrush(ring)
            painter.drawEllipse(center, radius, radius)

    def _paint_thinking(self, painter, center, color):
        painter.setPen(Qt.NoPen)
        for i in range(3):
            angle = self._phase * 0.09 + i * (2 * math.pi / 3)
            dx = 28 * math.cos(angle)
            dy = 28 * math.sin(angle)
            dot = QRectF(center.x() + dx - 5, center.y() + dy - 5, 10, 10)
            dot_color = QColor(color)
            dot_color.setAlpha(150 + i * 30)
            painter.setBrush(dot_color)
            painter.drawEllipse(dot)
        painter.setBrush(color)
        painter.drawEllipse(center, 8, 8)

    def _paint_speaking(self, painter, center, color):
        painter.setPen(Qt.NoPen)
        for i in range(7):
            height = 8 + 24 * abs(math.sin(self._phase * 0.18 + i * 0.55))
            x = center.x() - 36 + i * 12
            bar_color = QColor(color)
            bar_color.setAlpha(170)
            painter.setBrush(bar_color)
            painter.drawRoundedRect(
                QRectF(x - 3, center.y() - height / 2, 6, height),
                3,
                3,
            )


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
