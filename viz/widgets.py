"""Wspólne elementy interfejsu: widok drona, wykresy, kontrolki tempa."""

import math

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

BG = "#15171c"
PANEL = "#1d2027"
FG = "#c8ccd4"
MUTED = "#7d8590"
TARGET = "#80ed99"
DANGER = "#ef476f"
WIND = "#5aa9ff"

ACTION_NAMES = {0: "zmniejsz ciąg", 1: "utrzymaj ciąg", 2: "zwiększ ciąg"}
ACTION_COLORS = {0: "#ef476f", 1: "#8d99ae", 2: "#80ed99"}
REASONS = {"rozbicie": "rozbicie", "poza_zakresem": "poza zakresem",
           "bateria": "pusta bateria", "limit_krokow": "limit kroków"}

# (etykieta, mnożnik czasu rzeczywistego); inf = tak szybko, jak się da
SPEEDS = [("0.25×", 0.25), ("0.5×", 0.5), ("1× (czas rzecz.)", 1.0), ("2×", 2.0), ("5×", 5.0),
          ("20×", 20.0), ("100×", 100.0), ("MAX", math.inf)]


def speed_combo(default="1× (czas rzecz.)", allow_max=True):
    cb = QtWidgets.QComboBox()
    for label, val in SPEEDS:
        if val == math.inf and not allow_max:
            continue
        cb.addItem(label, val)
    cb.setCurrentText(default)
    return cb


def make_plot(title=None, left=None, bottom=None, legend=False):
    w = pg.PlotWidget()
    pi = w.getPlotItem()
    if title:
        pi.setTitle(title, color=FG, size="10pt")
    if left:
        pi.setLabel("left", left)
    if bottom:
        pi.setLabel("bottom", bottom)
    pi.showGrid(x=True, y=True, alpha=0.15)
    pi.setMenuEnabled(False)
    if legend:
        lg = pi.addLegend(offset=(-8, 8), labelTextColor=FG, labelTextSize="8pt")
        lg.setBrush(pg.mkBrush(21, 23, 28, 200))
    return w


def pen(color, width=2, style=None):
    p = pg.mkPen(color=color, width=width)
    if style == "dash":
        p.setStyle(QtCore.Qt.DashLine)
    elif style == "dot":
        p.setStyle(QtCore.Qt.DotLine)
    return p


def target_lines(plot, z_ref=5.0, eps=0.1):
    """Linia celu i pasek strefy docelowej na wykresie wysokości."""
    band = pg.LinearRegionItem(values=(z_ref - eps, z_ref + eps), orientation="horizontal",
                               movable=False, brush=pg.mkBrush(128, 237, 153, 45),
                               pen=pg.mkPen(None))
    band.setZValue(-10)
    plot.addItem(band)
    plot.addItem(pg.InfiniteLine(z_ref, angle=0, pen=pen(TARGET, 1, "dash")))


def section(title):
    lb = QtWidgets.QLabel(title)
    lb.setStyleSheet(f"color:{MUTED}; font-weight:600; text-transform:uppercase; "
                     "letter-spacing:1px; font-size:9pt; margin-top:6px;")
    return lb


def note(text, color=MUTED):
    lb = QtWidgets.QLabel(text)
    lb.setWordWrap(True)
    lb.setTextFormat(QtCore.Qt.RichText)
    lb.setStyleSheet(f"color:{color}; font-size:9pt;")
    return lb


def dspin(lo, hi, val, step, dec, tip=None):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    if tip:
        s.setToolTip(tip)
    return s


def ispin(lo, hi, val, tip=None):
    s = QtWidgets.QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    if tip:
        s.setToolTip(tip)
    return s


class DroneView(QtWidgets.QWidget):
    """Rysunek drona (lub kilku obok siebie) na skali wysokości.

    Każdy dron to słownik: label, color, z, v, u, b, wind, action, reason (None = leci).
    """

    def __init__(self, parent=None, z_ref=5.0, e_max=5.0, eps_e=0.1):
        super().__init__(parent)
        self.z_ref, self.e_max, self.eps_e = z_ref, e_max, eps_e
        self.z_lo, self.z_hi = -0.7, z_ref + e_max + 0.7
        self.drones = []
        self.phase = 0
        self.setMinimumSize(200, 380)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Expanding)

    def set_drones(self, drones):
        self.drones = drones
        self.phase += 1
        self.update()

    # współrzędne
    def _geom(self):
        top, bottom, left = 30, 72, 46
        return top, bottom, left, self.height() - top - bottom

    def _zy(self, z):
        top, _, _, H = self._geom()
        z = min(max(z, self.z_lo), self.z_hi)
        return top + (self.z_hi - z) / (self.z_hi - self.z_lo) * H

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        top, bottom, left, H = self._geom()
        # tło
        g = QtGui.QLinearGradient(0, top, 0, top + H)
        g.setColorAt(0, QtGui.QColor("#101a2c"))
        g.setColorAt(1, QtGui.QColor("#1c2a3e"))
        p.fillRect(self.rect(), QtGui.QColor(BG))
        p.fillRect(QtCore.QRectF(left, top, w - left - 6, H), g)
        # ziemia
        y0 = self._zy(0.0)
        p.fillRect(QtCore.QRectF(left, y0, w - left - 6, top + H - y0), QtGui.QColor("#3a2f25"))
        p.setPen(QtGui.QPen(QtGui.QColor("#7a5c3e"), 2))
        p.drawLine(QtCore.QPointF(left, y0), QtCore.QPointF(w - 6, y0))
        # skala
        f = p.font()
        f.setPointSizeF(8)
        p.setFont(f)
        for z in range(0, int(self.z_ref + self.e_max) + 1):
            y = self._zy(z)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 18), 1))
            p.drawLine(QtCore.QPointF(left, y), QtCore.QPointF(w - 6, y))
            p.setPen(QtGui.QColor(MUTED))
            p.drawText(QtCore.QRectF(0, y - 8, left - 6, 16), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"{z} m")
        # górna granica (z_ref + e_max)
        y_up = self._zy(self.z_ref + self.e_max)
        pe = QtGui.QPen(QtGui.QColor(DANGER), 1, QtCore.Qt.DashLine)
        p.setPen(pe)
        p.drawLine(QtCore.QPointF(left, y_up), QtCore.QPointF(w - 6, y_up))
        p.drawText(QtCore.QPointF(left + 4, y_up - 4), "granica zakresu (|e| > 5 m)")
        p.drawText(QtCore.QPointF(left + 4, y0 + 13), "ziemia (rozbicie)")
        # strefa docelowa i cel
        ya, yb = self._zy(self.z_ref + self.eps_e), self._zy(self.z_ref - self.eps_e)
        p.fillRect(QtCore.QRectF(left, ya, w - left - 6, max(2.0, yb - ya)), QtGui.QColor(128, 237, 153, 55))
        p.setPen(QtGui.QPen(QtGui.QColor(TARGET), 1, QtCore.Qt.DashLine))
        yt = self._zy(self.z_ref)
        p.drawLine(QtCore.QPointF(left, yt), QtCore.QPointF(w - 6, yt))
        # drony
        n = max(1, len(self.drones))
        col = (w - left - 6) / n
        for i, d in enumerate(self.drones):
            cx = left + col * (i + 0.5)
            self._draw_drone(p, d, cx, col)
        p.end()

    def _draw_drone(self, p, d, cx, col):
        top, bottom, left, H = self._geom()
        color = QtGui.QColor(d.get("color", "#4cc9f0"))
        z, u = d.get("z", 5.0), d.get("u", 0.5)
        failed = d.get("reason") in ("rozbicie", "poza_zakresem", "bateria")
        y = self._zy(z)
        scale = min(1.0, col / 120.0) if col < 120 else 1.0
        bw = 46 * scale
        # płomień ciągu (długość ~ u)
        if not failed:
            L = 6 + 46 * u * scale
            grad = QtGui.QLinearGradient(cx, y + 6, cx, y + 6 + L)
            grad.setColorAt(0, QtGui.QColor(255, 210, 90, 230))
            grad.setColorAt(1, QtGui.QColor(255, 90, 40, 0))
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(grad)
            for dx in (-bw * 0.42, bw * 0.42):
                poly = QtGui.QPolygonF([QtCore.QPointF(cx + dx - 5 * scale, y + 5),
                                        QtCore.QPointF(cx + dx + 5 * scale, y + 5),
                                        QtCore.QPointF(cx + dx, y + 5 + L)])
                p.drawPolygon(poly)
        # ramiona i wirniki
        body = color if not failed else color.darker(170)
        p.setPen(QtGui.QPen(body.darker(130), 3 * scale))
        p.drawLine(QtCore.QPointF(cx - bw * 0.5, y - 3), QtCore.QPointF(cx + bw * 0.5, y - 3))
        for dx in (-bw * 0.5, bw * 0.5):
            p.setPen(QtGui.QPen(QtGui.QColor(220, 225, 235, 160), 1.5))
            p.setBrush(QtGui.QColor(220, 225, 235, 40))
            sw = 15 * scale * (0.55 + 0.45 * abs(math.sin(self.phase * 0.9 + dx))) if not failed else 15 * scale
            p.drawEllipse(QtCore.QPointF(cx + dx, y - 7), sw, 2.6)
        # korpus
        p.setPen(QtGui.QPen(body.lighter(130), 1))
        p.setBrush(body)
        p.drawRoundedRect(QtCore.QRectF(cx - 12 * scale, y - 7, 24 * scale, 12), 4, 4)
        # akcja (mała strzałka nad dronem)
        a = d.get("action", -1)
        if a in (0, 2) and not failed:
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(ACTION_COLORS[a]))
            s = 1 if a == 2 else -1
            yy = y - 20
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(cx - 5, yy + 4 * s), QtCore.QPointF(cx + 5, yy + 4 * s),
                                           QtCore.QPointF(cx, yy - 5 * s)]))
        # wiatr (strzałka pionowa obok drona)
        wind = d.get("wind", 0.0)
        if wind == wind and abs(wind) > 1e-6 and not failed:  # nie NaN
            wx = cx + bw * 0.5 + 14
            L = max(-45.0, min(45.0, -wind * 22))  # dodatni wiatr = w górę = ujemne y
            p.setPen(QtGui.QPen(QtGui.QColor(WIND), 2))
            p.drawLine(QtCore.QPointF(wx, y), QtCore.QPointF(wx, y + L))
            hd = 5 if L > 0 else -5
            p.setBrush(QtGui.QColor(WIND))
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(wx - 4, y + L - hd), QtCore.QPointF(wx + 4, y + L - hd),
                                           QtCore.QPointF(wx, y + L)]))
        # błąd wysokości obok
        p.setPen(QtGui.QColor(FG))
        f = p.font()
        f.setPointSizeF(8)
        p.setFont(f)
        if not failed:
            p.drawText(QtCore.QRectF(cx - 40, y - 42, 80, 14), QtCore.Qt.AlignCenter, f"e = {z - self.z_ref:+.2f} m")
        else:
            p.setPen(QtGui.QPen(QtGui.QColor(DANGER), 3))
            p.drawLine(QtCore.QPointF(cx - 10, y - 14), QtCore.QPointF(cx + 10, y + 6))
            p.drawLine(QtCore.QPointF(cx + 10, y - 14), QtCore.QPointF(cx - 10, y + 6))
        # nazwa
        f.setPointSizeF(9)
        f.setBold(True)
        p.setFont(f)
        p.setPen(color)
        p.drawText(QtCore.QRectF(cx - col / 2, 4, col, 22), QtCore.Qt.AlignCenter, d.get("label", ""))
        # dół: bateria, ciąg, prędkość, powód zakończenia
        f.setBold(False)
        f.setPointSizeF(8)
        p.setFont(f)
        by = self.height() - bottom + 8
        bw2 = min(col - 16, 110)
        b = max(0.0, min(1.0, d.get("b", 1.0)))
        p.setPen(QtGui.QPen(QtGui.QColor(MUTED), 1))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRect(QtCore.QRectF(cx - bw2 / 2, by, bw2, 9))
        p.fillRect(QtCore.QRectF(cx - bw2 / 2 + 1, by + 1, (bw2 - 2) * b, 7),
                   QtGui.QColor("#80ed99") if b > 0.3 else QtGui.QColor(DANGER))
        p.setPen(QtGui.QColor(FG))
        p.drawText(QtCore.QRectF(cx - col / 2, by + 11, col, 14), QtCore.Qt.AlignCenter,
                   f"bateria {b:.3f}")
        p.drawText(QtCore.QRectF(cx - col / 2, by + 24, col, 14), QtCore.Qt.AlignCenter,
                   f"u={u:.2f}  v={d.get('v', 0.0):+.2f}")
        reason = d.get("reason")
        if reason:
            p.setPen(QtGui.QColor(DANGER if failed else TARGET))
            p.drawText(QtCore.QRectF(cx - col / 2, by + 38, col, 14), QtCore.Qt.AlignCenter,
                       "■ " + REASONS.get(reason, reason))


def drone_from_trace(trace, i, label=None, color="#4cc9f0"):
    """Stan drona z przebiegu w chwili i (i obcięte do długości przebiegu)."""
    a = trace.arrays()
    n = len(trace)
    j = min(i, n - 1)
    return {
        "label": label or trace.label, "color": color,
        "z": a["z"][j], "v": a["v"][j], "u": a["u"][j], "b": a["b"][j],
        "wind": a["wind"][j] if j > 0 else 0.0,
        "action": int(a["action"][j]) if j > 0 else -1,
        "reason": trace.reason if (trace.done and j == n - 1) else None,
    }


class QBars(pg.PlotWidget):
    """Wartości Q trzech akcji w bieżącym stanie, wybrana akcja wyróżniona."""

    def __init__(self):
        super().__init__()
        pi = self.getPlotItem()
        pi.setTitle("Q(s, a) w bieżącym stanie", color=FG, size="9pt")
        pi.setMenuEnabled(False)
        pi.showGrid(y=True, alpha=0.15)
        pi.getAxis("bottom").setTicks([[(0, "zmniejsz"), (1, "utrzymaj"), (2, "zwiększ")]])
        self.bars = pg.BarGraphItem(x=[0, 1, 2], height=[0, 0, 0], width=0.6,
                                    brushes=[ACTION_COLORS[k] for k in range(3)])
        self.addItem(self.bars)
        self.addItem(pg.InfiniteLine(0, angle=0, pen=pen(MUTED, 1)))
        self.setXRange(-0.6, 2.6, padding=0)

    def set_values(self, q, action, state=None):
        if q is None:
            self.bars.setOpts(height=[0, 0, 0])
            self.getPlotItem().setTitle("Q(s, a) w bieżącym stanie", color=FG, size="9pt")
            return
        brushes = []
        for k in range(3):
            c = QtGui.QColor(ACTION_COLORS[k])
            if k != action:
                c.setAlpha(90)
            brushes.append(c)
        self.bars.setOpts(height=list(q), brushes=brushes)
        lo, hi = min(0.0, float(min(q))), max(0.0, float(max(q)))
        pad = max(1.0, (hi - lo) * 0.15)
        self.setYRange(lo - pad, hi + pad, padding=0)
        s = f" · stan (i_e, i_v, i_u, i_b) = {tuple(int(x) for x in state)}" if state is not None else ""
        self.getPlotItem().setTitle("Q(s, a) w bieżącym stanie" + s, color=FG, size="9pt")
