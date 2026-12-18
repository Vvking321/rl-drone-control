"""Zakładka Ocena: porównanie agentów na tych samych epizodach + odtwarzacz epizodów."""

import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

import core
import widgets as W

ORDER = ["Q-learning", "PID", "progowy", "losowy"]


class EvalTab(QtWidgets.QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.queue = []          # [(nazwa, generator)]
        self.cur_name = None
        self.cur_gen = None
        self.cur_traces = []
        self.traces = {}         # nazwa -> lista przebiegów (indeks = ziarno - 1000)
        self.summaries = {}
        self.settings = None
        self.playing = False
        self.t_idx = 0
        self.acc = 0.0
        self.last_t = time.perf_counter()
        self._build()
        state.q_source_changed.connect(self._on_source)
        self._on_source(state.q_source)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    def _build(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        # --- górny pasek
        top = QtWidgets.QHBoxLayout()
        self.cb = {}
        for name in ORDER:
            c = QtWidgets.QCheckBox(name)
            c.setChecked(True)
            c.setStyleSheet(f"QCheckBox {{ color: {core.AGENT_COLORS[name]}; font-weight:600; }}")
            self.cb[name] = c
            top.addWidget(c)
        top.addSpacing(16)
        top.addWidget(QtWidgets.QLabel("epizody"))
        self.p_n = W.ispin(1, 10000, 100, "Ziarna 1000 … 1000+n−1, jak w skryptach")
        top.addWidget(self.p_n)
        top.addWidget(QtWidgets.QLabel("wiatr σ"))
        self.p_wind = W.dspin(0.0, 5.0, 0.5, 0.1, 2, "DroneAltitudeEnv(wind_std=...) [m/s²]")
        top.addWidget(self.p_wind)
        top.addWidget(QtWidgets.QLabel("αᵤ"))
        self.p_au = W.dspin(0.0, 5.0, 0.1, 0.05, 3, "env.alpha_u — waga kary za energię")
        top.addWidget(self.p_au)
        self.b_run = QtWidgets.QPushButton("▶ Uruchom ocenę")
        self.b_run.setObjectName("primary")
        self.b_run.clicked.connect(self._run)
        top.addWidget(self.b_run)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(180)
        top.addWidget(self.progress)
        top.addStretch(1)
        root.addLayout(top)
        self.l_src = W.note("")
        root.addWidget(self.l_src)

        # --- tabela
        self.table = QtWidgets.QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(["Agent", "Średni zwrot", "Sukces", "Porażki", "W strefie",
                                              "Energia", "Kroki", "Powody zakończenia", "Zgodność z results/"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(7, QtWidgets.QHeaderView.Stretch)
        self.table.setMaximumHeight(150)
        root.addWidget(self.table)

        # --- odtwarzacz
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(W.section("Odtwarzacz epizodu"))
        bar.addSpacing(8)
        bar.addWidget(QtWidgets.QLabel("ziarno"))
        self.p_seed = W.ispin(core.EVAL_SEED_START, core.EVAL_SEED_START + 99, core.EVAL_SEED_START,
                              "Epizod oceny (kliknij też punkt na wykresie zwrotów)")
        self.p_seed.valueChanged.connect(self._seed_changed)
        bar.addWidget(self.p_seed)
        self.b_play = QtWidgets.QPushButton("▶")
        self.b_play.setFixedWidth(44)
        self.b_play.clicked.connect(self._toggle_play)
        bar.addWidget(self.b_play)
        self.speed = W.speed_combo("2×", allow_max=False)
        bar.addWidget(self.speed)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self._scrub)
        bar.addWidget(self.slider, 1)
        self.l_time = QtWidgets.QLabel("t = 0.00 s")
        self.l_time.setObjectName("mono")
        self.l_time.setMinimumWidth(170)
        bar.addWidget(self.l_time)
        root.addLayout(bar)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.drone = W.DroneView()
        self.drone.setMinimumWidth(420)
        split.addWidget(self.drone)
        self.glw = pg.GraphicsLayoutWidget()
        self.p_z = self.glw.addPlot(row=0, col=0)
        self.p_u = self.glw.addPlot(row=1, col=0)
        self.p_r = self.glw.addPlot(row=2, col=0)
        self.p_all = self.glw.addPlot(row=3, col=0)
        for p, lab in ((self.p_z, "z [m]"), (self.p_u, "u [-]"), (self.p_r, "zwrot")):
            p.setLabel("left", lab)
            p.showGrid(x=True, y=True, alpha=0.15)
            p.setMenuEnabled(False)
            p.setXRange(0, 20, padding=0.01)
        self.p_u.setXLink(self.p_z)
        self.p_r.setXLink(self.p_z)
        self.p_r.setLabel("bottom", "czas [s]")
        W.target_lines(self.p_z)
        self.p_z.setYRange(0, 10.2)
        self.p_u.setYRange(0, 1)
        self.p_z.setTitle("Wybrany epizod", color=W.FG, size="10pt")
        self.cursors = []
        for p in (self.p_z, self.p_u, self.p_r):
            ln = pg.InfiniteLine(0, angle=90, pen=W.pen("#ffffff", 1, "dot"))
            p.addItem(ln)
            self.cursors.append(ln)
        self.p_all.setTitle("Zwrot w każdym epizodzie oceny — kliknij, aby wybrać epizod", color=W.FG, size="9pt")
        self.p_all.setLabel("bottom", "ziarno epizodu")
        self.p_all.setLabel("left", "zwrot")
        self.p_all.showGrid(x=True, y=True, alpha=0.15)
        self.p_all.setMenuEnabled(False)
        self.seed_line = pg.InfiniteLine(core.EVAL_SEED_START, angle=90, pen=W.pen("#ffffff", 1, "dash"))
        self.p_all.addItem(self.seed_line)
        self.p_all.scene().sigMouseClicked.connect(self._clicked)
        self.glw.ci.layout.setRowStretchFactor(0, 3)
        self.glw.ci.layout.setRowStretchFactor(1, 2)
        self.glw.ci.layout.setRowStretchFactor(2, 2)
        self.glw.ci.layout.setRowStretchFactor(3, 2)
        self.curves = {}
        for name in ORDER:
            col = core.AGENT_COLORS[name]
            self.curves[name] = {
                "z": self.p_z.plot(pen=W.pen(col, 2)),
                "u": self.p_u.plot(pen=W.pen(col, 1.5)),
                "r": self.p_r.plot(pen=W.pen(col, 1.8)),
                "all": self.p_all.plot(pen=W.pen(col, 1), symbol="o", symbolSize=4,
                                       symbolBrush=col, symbolPen=None),
            }
        split.addWidget(self.glw)
        split.setSizes([460, 900])
        root.addWidget(split, 1)
        root.addWidget(W.note("Wszyscy agenci startują w tym samym epizodzie (to samo ziarno = ta sama wysokość "
                              "startowa i te same podmuchy wiatru). Agenci bazowi to te same instancje i ta sama "
                              "kolejność co w run_baselines.py, więc wyniki są identyczne z results/baselines.csv."))

    # ----------------------------------------------------------- źródło Q
    def _on_source(self, src):
        has = src is not None
        self.cb["Q-learning"].setEnabled(has)
        if not has:
            self.cb["Q-learning"].setChecked(False)
            self.l_src.setText("Agent Q-learning: brak tablicy Q (wczytaj plik albo wytrenuj w zakładce Trening).")
        else:
            self.cb["Q-learning"].setChecked(True)
            extra = " — konfiguracja przyjęta z nazwy pliku (domyślne parametry skryptu)" if src.cfg_assumed else ""
            self.l_src.setText(f"Agent Q-learning: <b>{src.label}</b>{extra}")

    # --------------------------------------------------------------- ocena
    def _run(self):
        self.queue = []
        n, w, au = self.p_n.value(), self.p_wind.value(), self.p_au.value()
        self.settings = (n, w, au)
        base = {a.name: a for a in core.baseline_agents()}
        for name in ORDER:
            if not self.cb[name].isChecked():
                continue
            if name == "Q-learning":
                try:
                    agent = self.state.q_source.make_agent()
                except Exception as e:  # noqa: BLE001
                    QtWidgets.QMessageBox.warning(self, "Tablica Q", str(e))
                    continue
            else:
                agent = base[name]
            self.queue.append((name, core.evaluate_iter(agent, n, w, au)))
        self.traces, self.summaries = {}, {}
        self.table.setRowCount(0)
        self.progress.setMaximum(max(1, n * len(self.queue)))
        self.progress.setValue(0)
        self.p_seed.setMaximum(core.EVAL_SEED_START + n - 1)
        self._next_agent()
        self.b_run.setEnabled(False)

    def _next_agent(self):
        if self.queue:
            self.cur_name, self.cur_gen = self.queue.pop(0)
            self.cur_traces = []
        else:
            self.cur_name, self.cur_gen, self.cur_traces = None, None, []
            self.progress.setValue(self.progress.maximum())
            self.b_run.setEnabled(True)
            self._fill_overview()
            self._seed_changed()

    def _eval_chunk(self):
        t0 = time.perf_counter()
        while self.cur_gen is not None and time.perf_counter() - t0 < 0.014:
            try:
                self.cur_traces.append(next(self.cur_gen))
            except StopIteration:
                self.traces[self.cur_name] = self.cur_traces
                self.summaries[self.cur_name] = core.summarize_traces(self.cur_traces)
                self._add_row(self.cur_name)
                self._next_agent()
        done = sum(len(t) for t in self.traces.values()) + len(self.cur_traces)
        self.progress.setValue(done)

    def _reference_row(self, name):
        n, w, au = self.settings
        if name == "Q-learning":
            src = self.state.q_source
            c = src.cfg
            if (n, w, au) != (c.eval_episodes, c.wind_std, c.alpha_u):
                return None, f"wzorzec dotyczy oceny: {c.eval_episodes} ep., σ={c.wind_std:g}, αᵤ={c.alpha_u:g}"
            if src.eval_csv is not None:
                rows = core.read_csv_rows(src.eval_csv)
                return (rows[0] if rows else None), src.eval_csv.name
            row, path = core.reference_eval_for(c)
            return row, (f"results/{path.name}" if path else "brak pliku wzorca dla tej tablicy")
        if (n, w, au) != (100, 0.5, 0.1):
            return None, "inne ustawienia niż w run_baselines.py"
        return core.baseline_reference(name), "results/baselines.csv"

    def _add_row(self, name):
        s = self.summaries[name]
        r = self.table.rowCount()
        self.table.insertRow(r)
        ref, label = self._reference_row(name)
        if ref is None:
            match, color = f"— ({label})", W.MUTED
        else:
            ok, diffs = core.compare_summary(s, ref)
            match, color = (f"✓ identyczne ({label})", W.TARGET) if ok else (f"✗ {'; '.join(diffs)}", W.DANGER)
        vals = [name, f"{s['mean_return']:.1f} ± {s['std_return']:.1f}", f"{s['success_rate']:.0%}",
                f"{s['failure_rate']:.0%}", f"{s['mean_zone_fraction']:.1%}", f"{s['mean_energy_used']:.3f}",
                f"{s['mean_steps']:.1f}", s["end_reasons"].replace("_", " "), match]
        for c, v in enumerate(vals):
            it = QtWidgets.QTableWidgetItem(v)
            if c == 0:
                it.setForeground(QtGui.QColor(core.AGENT_COLORS[name]))
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            if c == 8:
                it.setForeground(QtGui.QColor(color))
            self.table.setItem(r, c, it)

    def _fill_overview(self):
        for name in ORDER:
            tr = self.traces.get(name)
            if tr:
                self.curves[name]["all"].setData([t.seed for t in tr], [t.total for t in tr])
            else:
                self.curves[name]["all"].setData([], [])

    # ---------------------------------------------------------- odtwarzacz
    def _clicked(self, ev):
        vb = self.p_all.vb
        if not self.p_all.sceneBoundingRect().contains(ev.scenePos()):
            return
        x = vb.mapSceneToView(ev.scenePos()).x()
        self.p_seed.setValue(int(round(x)))

    def _current(self):
        i = self.p_seed.value() - core.EVAL_SEED_START
        return {n: t[i] for n, t in self.traces.items() if i < len(t)}

    def _seed_changed(self, *_):
        cur = self._current()
        self.seed_line.setValue(self.p_seed.value())
        n_max = max((len(t) for t in cur.values()), default=1)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n_max - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.t_idx = 0
        for name in ORDER:
            c = self.curves[name]
            tr = cur.get(name)
            if tr is None:
                for k in ("z", "u", "r"):
                    c[k].setData([], [])
                continue
            a = tr.arrays()
            c["z"].setData(a["t"], a["z"])
            c["u"].setData(a["t"], a["u"])
            c["r"].setData(a["t"], a["ret"])
        rets = "   ".join(f"{n}: {t.total:.1f}" for n, t in cur.items())
        self.p_z.setTitle(f"Epizod {self.p_seed.value()}   {rets}", color=W.FG, size="10pt")
        self._show()

    def _toggle_play(self):
        if not self.traces:
            return
        if self.t_idx >= self.slider.maximum():
            self.t_idx = 0
        self.playing = not self.playing
        self.b_play.setText("⏸" if self.playing else "▶")
        self.last_t = time.perf_counter()
        self.acc = 0.0

    def _scrub(self, v):
        self.t_idx = v
        self._show()

    def _show(self):
        cur = self._current()
        drones = []
        for name in ORDER:
            if name in cur:
                drones.append(W.drone_from_trace(cur[name], self.t_idx, name, core.AGENT_COLORS[name]))
        if not drones:
            drones = [{"label": "uruchom ocenę", "color": W.MUTED, "z": 5, "u": 0.5, "b": 1, "v": 0}]
        self.drone.set_drones(drones)
        t = self.t_idx * 0.05
        for ln in self.cursors:
            ln.setValue(t)
        self.l_time.setText(f"t = {t:5.2f} s · krok {self.t_idx}")

    def _tick(self):
        now = time.perf_counter()
        dt, self.last_t = now - self.last_t, now
        if self.cur_gen is not None:
            self._eval_chunk()
        if self.playing and self.isVisible():
            self.acc += dt * self.speed.currentData() / 0.05
            n = int(self.acc)
            self.acc -= n
            if n:
                v = min(self.slider.maximum(), self.t_idx + n)
                self.slider.setValue(v)
                if v >= self.slider.maximum():
                    self.playing = False
                    self.b_play.setText("▶")
            elif self.isVisible():
                self.drone.update()
