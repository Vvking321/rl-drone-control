"""Zakładka Piaskownica: swobodny lot z wiatrem zmienianym w locie i ręcznymi podmuchami.

To jedyne miejsce w aplikacji, które wychodzi poza protokół eksperymentów:
zmiana siły wiatru w trakcie epizodu i ręczny podmuch (dodanie prędkości) nie
występują w projekcie. Sama fizyka, nagroda i agenci są nadal z src/.
"""

import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

import core
import widgets as W

CONTROLLERS = ["Q-learning", "PID", "progowy", "losowy", "ręcznie"]
WINDOW_S = 20.0


class SandboxTab(QtWidgets.QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.env = None
        self.agent = None
        self.obs = None
        self.trace = None
        self.running = True
        self.acc = 0.0
        self.last_t = time.perf_counter()
        self.restart_at = None
        self.keys = set()
        self._build()
        state.q_source_changed.connect(self._on_source)
        self._on_source(state.q_source)
        self.restart()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    def _build(self):
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        left = QtWidgets.QWidget()
        left.setMaximumWidth(330)
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(4, 0, 8, 0)
        banner = W.note("<b>Piaskownica — poza protokołem eksperymentów.</b> Zmiana wiatru w trakcie lotu "
                        "i ręczne podmuchy nie występują w projekcie, więc wyników stąd nie porównuj z raportem. "
                        "Fizyka, nagroda i agenci są te same co w src/.", "#ffb703")
        banner.setStyleSheet("color:#ffb703; background:#2a2418; border:1px solid #5a4a20; "
                             "border-radius:6px; padding:8px; font-size:9pt;")
        lv.addWidget(banner)
        lv.addWidget(W.section("Sterownik"))
        self.ctrl = QtWidgets.QComboBox()
        self.ctrl.addItems(CONTROLLERS)
        self.ctrl.setCurrentText("PID")
        self.ctrl.currentTextChanged.connect(lambda _: self.restart())
        lv.addWidget(self.ctrl)
        self.l_ctrl = W.note("")
        lv.addWidget(self.l_ctrl)

        lv.addWidget(W.section("Wiatr (w locie)"))
        row = QtWidgets.QHBoxLayout()
        self.wind_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.wind_slider.setRange(0, 400)
        self.wind_slider.setValue(50)
        self.l_wind = QtWidgets.QLabel("σ = 0.50 m/s²")
        self.l_wind.setMinimumWidth(95)
        self.wind_slider.valueChanged.connect(self._wind_changed)
        row.addWidget(self.wind_slider, 1)
        row.addWidget(self.l_wind)
        lv.addLayout(row)
        lv.addWidget(W.note("Odchylenie standardowe losowych podmuchów (w projekcie: 0,5)."))
        lv.addWidget(W.section("Ręczny podmuch"))
        row = QtWidgets.QHBoxLayout()
        self.p_gust = W.dspin(0.1, 5.0, 1.5, 0.1, 1, "Natychmiastowa zmiana prędkości pionowej [m/s]")
        b_up = QtWidgets.QPushButton("⬆ w górę")
        b_dn = QtWidgets.QPushButton("⬇ w dół")
        b_up.clicked.connect(lambda: self.gust(+1))
        b_dn.clicked.connect(lambda: self.gust(-1))
        row.addWidget(self.p_gust)
        row.addWidget(QtWidgets.QLabel("m/s"))
        row.addWidget(b_up)
        row.addWidget(b_dn)
        lv.addLayout(row)

        lv.addWidget(W.section("Lot"))
        form = QtWidgets.QFormLayout()
        self.p_seed = W.ispin(0, 10**6, 2024, "Ziarno: wysokość startowa i podmuchy")
        self.speed = W.speed_combo("1× (czas rzecz.)", allow_max=False)
        form.addRow("ziarno", self.p_seed)
        form.addRow("tempo", self.speed)
        lv.addLayout(form)
        self.c_nolimit = QtWidgets.QCheckBox("bez limitu 400 kroków")
        self.c_auto = QtWidgets.QCheckBox("auto-restart po zakończeniu lotu (następne ziarno)")
        self.c_auto.setChecked(True)
        lv.addWidget(self.c_nolimit)
        lv.addWidget(self.c_auto)
        row = QtWidgets.QHBoxLayout()
        self.b_pause = QtWidgets.QPushButton("⏸ Pauza")
        self.b_pause.clicked.connect(self._toggle)
        b_restart = QtWidgets.QPushButton("↺ Restart")
        b_restart.setObjectName("primary")
        b_restart.clicked.connect(self.restart)
        row.addWidget(self.b_pause)
        row.addWidget(b_restart)
        lv.addLayout(row)
        self.l_stat = QtWidgets.QLabel()
        self.l_stat.setObjectName("mono")
        lv.addWidget(self.l_stat)
        lv.addStretch(1)
        root.addWidget(left)

        self.drone = W.DroneView()
        self.drone.setMinimumWidth(300)
        root.addWidget(self.drone, 1)

        self.glw = pg.GraphicsLayoutWidget()
        self.p_z = self.glw.addPlot(row=0, col=0)
        self.p_u = self.glw.addPlot(row=1, col=0)
        self.p_w = self.glw.addPlot(row=2, col=0)
        self.p_r = self.glw.addPlot(row=3, col=0)
        for p, lab in ((self.p_z, "z [m]"), (self.p_u, "u [-]"), (self.p_w, "wiatr [m/s²]"), (self.p_r, "zwrot")):
            p.setLabel("left", lab)
            p.showGrid(x=True, y=True, alpha=0.15)
            p.setMenuEnabled(False)
        for p in (self.p_u, self.p_w, self.p_r):
            p.setXLink(self.p_z)
        self.p_r.setLabel("bottom", "czas [s]")
        W.target_lines(self.p_z)
        self.p_z.setYRange(0, 10.2)
        self.p_u.setYRange(0, 1)
        self.p_z.setTitle("Lot (ostatnie 20 s)", color=W.FG, size="10pt")
        self.c_z = self.p_z.plot(pen=W.pen("#4cc9f0", 2))
        self.c_u = self.p_u.plot(pen=W.pen("#ffb703", 1.5))
        self.c_w = self.p_w.plot(pen=W.pen(W.WIND, 1))
        self.c_r = self.p_r.plot(pen=W.pen("#ffffff", 1.8))
        self.gust_marks = pg.ScatterPlotItem(symbol="t1", size=12, brush=pg.mkBrush("#ffb703"), pen=None)
        self.p_z.addItem(self.gust_marks)
        root.addWidget(self.glw, 2)

    # ------------------------------------------------------------------ logika
    def _on_source(self, src):
        model = self.ctrl.model()
        item = model.item(0)
        item.setEnabled(src is not None)
        if src is None and self.ctrl.currentText() == "Q-learning":
            self.ctrl.setCurrentText("PID")
        elif self.ctrl.currentText() == "Q-learning":
            self.restart()

    def _wind_changed(self, v):
        s = v / 100.0
        self.l_wind.setText(f"σ = {s:.2f} m/s²")
        if self.env is not None:
            self.env.wind_std = s

    def _make_agent(self):
        name = self.ctrl.currentText()
        if name == "Q-learning":
            src = self.state.q_source
            self.l_ctrl.setText(f"Tablica Q: {src.label}" if src else "")
            return src.make_agent() if src else None
        if name == "ręcznie":
            self.l_ctrl.setText("<b>Steruj strzałkami ↑ / ↓</b> (trzymaj = zwiększ / zmniejsz ciąg, "
                                "puść = utrzymaj). Zawis to u = 0,5.")
            return None
        self.l_ctrl.setText("")
        return {"PID": core.PIDAgent, "progowy": core.ThresholdAgent}.get(
            name, lambda: core.RandomAgent(seed=self.p_seed.value()))()

    def restart(self):
        self.env = core.make_env(wind_std=self.wind_slider.value() / 100.0,
                                 max_steps=10**9 if self.c_nolimit.isChecked() else 400)
        self.agent = self._make_agent()
        self.obs, info = self.env.reset(seed=self.p_seed.value())
        if self.agent is not None:
            self.agent.reset()
        self.trace = core.Trace(self.env, self.obs, info, self.p_seed.value(), self.ctrl.currentText())
        self.restart_at = None
        self.acc = 0.0
        self._render()

    def gust(self, sign):
        if self.env is None or self.trace.done:
            return
        self.env.v += sign * self.p_gust.value()
        self.trace.gusts.append((self.trace.steps * self.env.dt, self.env.z))

    def _toggle(self):
        self.running = not self.running
        self.b_pause.setText("⏸ Pauza" if self.running else "▶ Wznów")

    def _action(self):
        if self.agent is None:  # ręcznie
            if QtCore.Qt.Key_Up in self.keys and QtCore.Qt.Key_Down not in self.keys:
                return 2
            if QtCore.Qt.Key_Down in self.keys and QtCore.Qt.Key_Up not in self.keys:
                return 0
            return 1
        return self.agent.act(self.obs)

    def handle_key(self, ev, pressed):
        """Wywoływane z filtra zdarzeń aplikacji (strzałki w trybie ręcznym)."""
        if self.ctrl.currentText() != "ręcznie" or not self.isVisible():
            return False
        if ev.key() in (QtCore.Qt.Key_Up, QtCore.Qt.Key_Down):
            if not ev.isAutoRepeat():
                (self.keys.add if pressed else self.keys.discard)(ev.key())
            return True
        return False

    def _tick(self):
        now = time.perf_counter()
        dt, self.last_t = now - self.last_t, now
        if not self.isVisible():
            return
        if self.restart_at is not None and now >= self.restart_at:
            self.p_seed.setValue(self.p_seed.value() + 1)
            self.restart()
        if self.running and not self.trace.done:
            self.acc += dt * self.speed.currentData() / self.env.dt
            n = int(self.acc)
            self.acc = min(self.acc - n, 1.0)
            for _ in range(n):
                qv, st = core.q_info(self.agent, self.obs)
                a = self._action()
                self.obs, r, term, trunc, info = self.env.step(a)
                self.trace.add(self.env, a, r, self.obs, term, trunc, info, qv, st)
                if self.trace.done:
                    if self.c_auto.isChecked():
                        self.restart_at = now + 1.5
                    break
        self._render()

    def _render(self):
        tr = self.trace
        a = tr.arrays()
        i = len(tr) - 1
        self.drone.set_drones([W.drone_from_trace(tr, i, self.ctrl.currentText(),
                                                  core.AGENT_COLORS[self.ctrl.currentText()])])
        t = a["t"]
        k = np.searchsorted(t, t[-1] - WINDOW_S)
        self.c_z.setData(t[k:], a["z"][k:])
        self.c_u.setData(t[k:], a["u"][k:])
        self.c_w.setData(t[k:], a["wind"][k:])
        self.c_r.setData(t[k:], a["ret"][k:])
        lo = max(0.0, t[-1] - WINDOW_S)
        self.p_z.setXRange(lo, lo + WINDOW_S, padding=0)
        g = [(gt, gz) for gt, gz in tr.gusts if gt >= lo]
        self.gust_marks.setData([x for x, _ in g], [y for _, y in g])
        in_zone = tr.in_zone / tr.steps if tr.steps else 0.0
        status = "leci" if not tr.done else W.REASONS.get(tr.reason, tr.reason)
        self.l_stat.setText(f"czas     {t[-1]:7.2f} s\nkroki    {tr.steps:7d}\nzwrot    {tr.total:7.1f}\n"
                            f"w strefie {in_zone:6.1%}\nstan     {status}")
