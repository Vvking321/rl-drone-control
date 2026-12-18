"""Zakładka Tablica Q: wyuczona strategia i wartości stanów w siatce (błąd e × prędkość v)."""

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

import core
import widgets as W
from agents.qlearning import E_EDGES, V_EDGES

UNVISITED = (43, 45, 53, 255)


def _rgba(hexcol):
    c = QtGui.QColor(hexcol)
    return (c.red(), c.green(), c.blue(), 255)


class GridPlot(pg.PlotWidget):
    def __init__(self, title):
        super().__init__()
        pi = self.getPlotItem()
        pi.setTitle(title, color=W.FG, size="10pt")
        pi.setMenuEnabled(False)
        pi.setMouseEnabled(x=False, y=False)
        pi.hideButtons()
        self.img = pg.ImageItem()
        self.addItem(self.img)
        ne, nv = len(E_EDGES) + 1, len(V_EDGES) + 1
        pi.getAxis("bottom").setTicks([[(i + 0.5, s) for i, s in enumerate(core.edges_labels(V_EDGES))]])
        pi.getAxis("left").setTicks([[(i + 0.5, s) for i, s in enumerate(core.edges_labels(E_EDGES))]])
        pi.setLabel("bottom", "prędkość v [m/s]")
        pi.setLabel("left", "błąd wysokości e = z − 5 [m]")
        pi.getAxis("bottom").setStyle(tickFont=QtGui.QFont("", 8))
        pi.getAxis("left").setStyle(tickFont=QtGui.QFont("", 8))
        self.setXRange(0, nv, padding=0)
        self.setYRange(0, ne, padding=0)
        self.texts = []
        for i in range(ne):
            row = []
            for j in range(nv):
                t = pg.TextItem("", anchor=(0.5, 0.5), color="#0d0f13")
                t.setPos(j + 0.5, i + 0.5)
                self.addItem(t)
                row.append(t)
            self.texts.append(row)
        # strefa docelowa: środkowy przedział e
        mid = E_EDGES.index(0.1) if 0.1 in E_EDGES else None
        if mid is not None:
            r = QtWidgets.QGraphicsRectItem(0, mid, nv, 1)
            r.setPen(pg.mkPen(W.TARGET, width=2, style=QtCore.Qt.DashLine))
            self.addItem(r)


class QTableTab(QtWidgets.QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self._build()
        state.q_source_changed.connect(lambda _: self.refresh())
        state.trainer_changed.connect(lambda _: self._sources_changed())
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._auto)
        self.timer.start(700)
        self._sources_changed()

    def _build(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("źródło"))
        self.src = QtWidgets.QComboBox()
        self.src.currentIndexChanged.connect(self.refresh)
        bar.addWidget(self.src)
        bar.addSpacing(16)
        bar.addWidget(QtWidgets.QLabel("ciąg u ="))
        self.u = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.u.setRange(0, 20)
        self.u.setValue(10)
        self.u.setMaximumWidth(320)
        self.u.valueChanged.connect(self.refresh)
        bar.addWidget(self.u)
        self.l_u = QtWidgets.QLabel("0.50")
        self.l_u.setObjectName("mono")
        bar.addWidget(self.l_u)
        bar.addSpacing(16)
        for k in range(3):
            lb = QtWidgets.QLabel(f"■ {W.ACTION_NAMES[k]}")
            lb.setStyleSheet(f"color:{W.ACTION_COLORS[k]}; font-weight:600;")
            bar.addWidget(lb)
        lb = QtWidgets.QLabel("■ wszystkie Q = 0 (stan nieodwiedzony)")
        lb.setStyleSheet("color:#5a5f6b;")
        bar.addWidget(lb)
        bar.addStretch(1)
        root.addLayout(bar)
        self.l_stat = W.note("")
        root.addWidget(self.l_stat)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.g_act = GridPlot("Akcja zachłanna argmax Q(s, a)")
        self.g_val = GridPlot("Wartość stanu max Q(s, a)")
        split.addWidget(self.g_act)
        split.addWidget(self.g_val)
        root.addWidget(split, 1)
        info = W.note(
            "Przekrój tablicy Q dla jednego poziomu ciągu u (bateria ma jeden przedział). Wiersze to przedziały "
            "błędu wysokości (na górze dron za wysoko), kolumny to przedziały prędkości — dokładnie te z "
            "src/agents/qlearning.py. Zielona ramka to strefa docelowa |e| < 0,1 m. Dobrze nauczona strategia "
            "ma ukośną granicę między „zwiększ” a „zmniejsz”: dron za nisko lub opadający → zwiększ ciąg. "
            "Wybierz źródło „uczenie na żywo”, aby oglądać, jak tablica zmienia się w trakcie treningu.")
        info.setMinimumHeight(48)
        root.addWidget(info)

    def _sources_changed(self):
        cur = self.src.currentData()
        self.src.blockSignals(True)
        self.src.clear()
        self.src.addItem("aktywna tablica Q (ocena / piaskownica)", "active")
        if self.state.trainer is not None:
            self.src.addItem("uczenie na żywo (zakładka Trening)", "live")
        i = self.src.findData(cur)
        self.src.setCurrentIndex(max(0, i))
        self.src.blockSignals(False)
        self.refresh()

    def _q(self):
        if self.src.currentData() == "live" and self.state.trainer is not None:
            tr = self.state.trainer
            return tr.agent.q, f"uczenie na żywo — epizod {tr.ep} / {tr.cfg.episodes}"
        s = self.state.q_source
        return (s.q, s.label) if s is not None else (None, "brak tablicy Q")

    def _auto(self):
        if self.isVisible() and self.src.currentData() == "live":
            self.refresh()

    def refresh(self, *_):
        ui = self.u.value()
        self.l_u.setText(f"{ui * 0.05:.2f}")
        q, label = self._q()
        if q is None:
            self.l_stat.setText(label)
            for g in (self.g_act, self.g_val):
                g.img.clear()
                for row in g.texts:
                    for t in row:
                        t.setText("")
            return
        sl = q[:, :, ui, 0, :]          # (e, v, akcja)
        visited = np.any(sl != 0, axis=-1)
        all_vis = np.any(q != 0, axis=-1).sum()
        n_states = int(np.prod(q.shape[:-1]))
        self.l_stat.setText(f"<b>{label}</b> · stanów z niezerowymi Q (≈ odwiedzonych): {all_vis} / {n_states} "
                            f"· w tym przekroju: {visited.sum()} / {visited.size}")
        greedy = np.argmax(sl, axis=-1)
        vmax = sl.max(axis=-1)
        ne, nv = visited.shape
        act = np.zeros((ne, nv, 4), dtype=np.ubyte)
        cols = {k: _rgba(W.ACTION_COLORS[k]) for k in range(3)}
        arrows = {0: "▼", 1: "■", 2: "▲"}
        for i in range(ne):
            for j in range(nv):
                act[i, j] = cols[greedy[i, j]] if visited[i, j] else UNVISITED
                self.g_act.texts[i][j].setText(arrows[greedy[i, j]] if visited[i, j] else "")
        self.g_act.img.setImage(act, levels=None)
        self.g_act.img.setRect(QtCore.QRectF(0, 0, nv, ne))
        vals = vmax[visited]
        lo, hi = (float(vals.min()), float(vals.max())) if vals.size else (0.0, 1.0)
        cmap = pg.colormap.get("viridis")
        norm = (vmax - lo) / (hi - lo if hi > lo else 1.0)
        rgba = cmap.map(np.clip(norm, 0, 1).ravel(), mode="byte").reshape(ne, nv, 4)
        rgba[~visited] = UNVISITED
        self.g_val.img.setImage(rgba, levels=None)
        self.g_val.img.setRect(QtCore.QRectF(0, 0, nv, ne))
        for i in range(ne):
            for j in range(nv):
                t = self.g_val.texts[i][j]
                if visited[i, j]:
                    t.setText(f"{vmax[i, j]:.0f}")
                    t.setColor("#0d0f13" if norm[i, j] > 0.55 else "#e8eaf0")
                else:
                    t.setText("")
