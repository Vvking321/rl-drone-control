"""Zakładka Trening: uczenie agenta Q-learning na żywo (1:1 z experiments/train_qlearning.py)."""

import math
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

import core
import widgets as W


class TrainingTab(QtWidgets.QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.trainer = None
        self.running = False
        self.acc = 0.0
        self.last_t = time.perf_counter()
        self.hold_until = 0.0
        self.stop_at = None
        self.ref = None
        self.ref_label = None
        self.checked = 0
        self.mismatch = None
        self.eval_gen = None
        self.eval_traces = []
        self.eval_summary = None
        self.eval_ref_row = None
        self.eval_ref_label = None
        self._last_curve = 0.0
        self._shown_trace = None
        self._shown_len = -1
        self._build()
        state.loaded_changed.connect(self._on_loaded)
        self._on_params_changed()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    # ------------------------------------------------------------------ UI
    def _build(self):
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root.addWidget(split)

        # --- lewy panel: parametry i sterowanie
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(4, 0, 8, 0)
        d = core.TrainConfig()
        lv.addWidget(W.section("Parametry uczenia"))
        form = QtWidgets.QFormLayout()
        self.p_episodes = W.ispin(1, 1_000_000, d.episodes, "--episodes")
        self.p_alpha = W.dspin(0.0001, 1.0, d.alpha, 0.01, 4, "--alpha (współczynnik uczenia)")
        self.p_gamma = W.dspin(0.0, 1.0, d.gamma, 0.01, 4, "--gamma (dyskontowanie)")
        self.p_eps_end = W.dspin(0.0, 1.0, d.eps_end, 0.01, 3, "--eps-end")
        self.p_decay = W.dspin(0.0, 1.0, d.eps_decay_frac, 0.05, 3, "--eps-decay-frac")
        self.p_seed = W.ispin(0, 99999, d.seed, "--seed (ziarna uczenia: 10000 + seed·100000 + nr epizodu)")
        self.p_eval = W.ispin(1, 10000, d.eval_episodes, "--eval-episodes (ziarna 1000, 1001, ...)")
        form.addRow("epizody", self.p_episodes)
        form.addRow("α", self.p_alpha)
        form.addRow("γ", self.p_gamma)
        form.addRow("ε końcowe", self.p_eps_end)
        form.addRow("spadek ε (część)", self.p_decay)
        form.addRow("ziarno", self.p_seed)
        form.addRow("epizody oceny", self.p_eval)
        lv.addLayout(form)
        lv.addWidget(W.section("Środowisko"))
        form2 = QtWidgets.QFormLayout()
        self.p_wind = W.dspin(0.0, 5.0, d.wind_std, 0.1, 2, "DroneAltitudeEnv(wind_std=...) [m/s²] — uczenie i ocena (E5)")
        self.p_alpha_u = W.dspin(0.0, 5.0, d.alpha_u, 0.05, 3, "env.alpha_u — waga kary za energię (E6)")
        form2.addRow("wiatr σ [m/s²]", self.p_wind)
        form2.addRow("waga energii αᵤ", self.p_alpha_u)
        lv.addLayout(form2)
        self.params = [self.p_episodes, self.p_alpha, self.p_gamma, self.p_eps_end, self.p_decay,
                       self.p_seed, self.p_eval, self.p_wind, self.p_alpha_u]
        for p in self.params:
            p.valueChanged.connect(self._on_params_changed)
        row = QtWidgets.QHBoxLayout()
        self.b_defaults = QtWidgets.QPushButton("Domyślne")
        self.b_defaults.setToolTip("Ustawienia jak w train_qlearning.py bez argumentów")
        self.b_from_loaded = QtWidgets.QPushButton("Z wczytanego")
        self.b_from_loaded.setToolTip("Parametry wczytanego przebiegu — powtórzenie eksperymentu")
        row.addWidget(self.b_defaults)
        row.addWidget(self.b_from_loaded)
        lv.addLayout(row)
        self.b_defaults.clicked.connect(lambda: self._set_params(core.TrainConfig(seed=self.p_seed.value())))
        self.b_from_loaded.clicked.connect(lambda: self.state.loaded and self._set_params(self.state.loaded.cfg))
        self.l_cfg = W.note("")
        lv.addWidget(self.l_cfg)

        lv.addWidget(W.section("Sterowanie"))
        row = QtWidgets.QHBoxLayout()
        self.b_start = QtWidgets.QPushButton("▶ Start")
        self.b_start.setObjectName("primary")
        self.b_step = QtWidgets.QPushButton("Krok")
        self.b_step.setToolTip("Jeden krok symulacji (gdy wstrzymane)")
        self.b_reset = QtWidgets.QPushButton("Reset")
        row.addWidget(self.b_start, 2)
        row.addWidget(self.b_step, 1)
        row.addWidget(self.b_reset, 1)
        lv.addLayout(row)
        self.b_start.clicked.connect(self._toggle)
        self.b_step.clicked.connect(self._single_step)
        self.b_reset.clicked.connect(self._reset)
        form3 = QtWidgets.QFormLayout()
        self.speed = W.speed_combo("1× (czas rzecz.)")
        self.speed.setToolTip("Tempo: 1× = 20 kroków/s jak w rzeczywistości (Δt = 0,05 s). "
                              "MAX = pełna prędkość obliczeń, rysowany jest ostatni ukończony epizod.")
        form3.addRow("tempo", self.speed)
        lv.addLayout(form3)
        row = QtWidgets.QHBoxLayout()
        self.p_goto = W.ispin(1, 1_000_000, 4000, "Numer epizodu, od którego chcesz oglądać")
        self.b_goto = QtWidgets.QPushButton("Przewiń do epizodu")
        self.b_goto.setToolTip("Liczy na pełnej prędkości do wskazanego epizodu i zwalnia do 1×. "
                               "Uczenie jest deterministyczne, więc to dokładnie ten sam epizod co w skrypcie.")
        row.addWidget(self.p_goto)
        row.addWidget(self.b_goto)
        lv.addLayout(row)
        self.b_goto.clicked.connect(self._goto)

        lv.addWidget(W.section("Postęp"))
        self.l_status = QtWidgets.QLabel()
        self.l_status.setObjectName("mono")
        lv.addWidget(self.l_status)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        lv.addWidget(self.progress)
        lv.addWidget(W.section("Zgodność z projektem"))
        self.l_match = W.note("")
        lv.addWidget(self.l_match)
        lv.addWidget(W.section("Ocena po uczeniu"))
        self.l_eval = W.note("Po zakończeniu uczenia agent jest oceniany zachłannie na epizodach 1000+, "
                             "dokładnie jak w skrypcie.")
        lv.addWidget(self.l_eval)
        self.b_save = QtWidgets.QPushButton("Zapisz przebieg do results/viz/")
        self.b_save.setEnabled(False)
        self.b_save.clicked.connect(self._save)
        lv.addWidget(self.b_save)
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(300)
        scroll.setMaximumWidth(360)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        split.addWidget(scroll)

        # --- środek: dron
        mid = QtWidgets.QWidget()
        mv = QtWidgets.QVBoxLayout(mid)
        mv.setContentsMargins(0, 0, 0, 0)
        self.drone = W.DroneView()
        mv.addWidget(self.drone, 1)
        self.l_info = QtWidgets.QLabel()
        self.l_info.setObjectName("mono")
        self.l_info.setWordWrap(True)
        mv.addWidget(self.l_info)
        mid.setMinimumWidth(310)
        split.addWidget(mid)

        # --- prawa strona: wykresy
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.p_curve = W.make_plot("Krzywa uczenia", "zwrot", "epizod uczenia", legend=True)
        pi = self.p_curve.getPlotItem()
        self.c_ret = pi.plot(pen=W.pen("#59606b", 1), name="zwrot w epizodzie")
        self.c_avg = pi.plot(pen=W.pen("#4cc9f0", 2.5), name="średnia krocząca (100)")
        self.c_ref = pi.plot(pen=W.pen("#ffffff", 1.2, "dash"), name="wzorzec: średnia (100)")
        self.c_eps_legend = pi.plot(pen=W.pen("#ffb703", 1.5, "dot"), name="ε (prawa oś)")
        pi.showAxis("right")
        pi.getAxis("right").setLabel("ε")
        self.vb_eps = pg.ViewBox()
        pi.scene().addItem(self.vb_eps)
        pi.getAxis("right").linkToView(self.vb_eps)
        self.vb_eps.setXLink(pi)
        self.vb_eps.setYRange(0, 1.05, padding=0)
        self.c_eps = pg.PlotCurveItem(pen=W.pen("#ffb703", 1.5, "dot"))
        self.vb_eps.addItem(self.c_eps)
        pi.vb.sigResized.connect(lambda: self.vb_eps.setGeometry(pi.vb.sceneBoundingRect()))
        self.ep_marker = pg.InfiniteLine(0, angle=90, pen=W.pen("#ffffff", 1, "dot"))
        pi.addItem(self.ep_marker)
        right.addWidget(self.p_curve)

        self.glw = pg.GraphicsLayoutWidget()
        self.p_z = self.glw.addPlot(row=0, col=0)
        self.p_v = self.glw.addPlot(row=1, col=0)
        self.p_u = self.glw.addPlot(row=2, col=0)
        for p, lab in ((self.p_z, "z [m]"), (self.p_v, "v [m/s]"), (self.p_u, "u [-]")):
            p.setLabel("left", lab)
            p.showGrid(x=True, y=True, alpha=0.15)
            p.setMenuEnabled(False)
            p.setXRange(0, 20, padding=0.01)
        self.p_v.setXLink(self.p_z)
        self.p_u.setXLink(self.p_z)
        self.p_u.setLabel("bottom", "czas w epizodzie [s]")
        self.p_z.setTitle("Bieżący epizod", color=W.FG, size="10pt")
        W.target_lines(self.p_z)
        self.p_z.setYRange(0, 10.2)
        self.p_u.setYRange(0, 1.0)
        self.p_v.addItem(pg.InfiniteLine(0, angle=0, pen=W.pen(W.MUTED, 1)))
        self.c_z = self.p_z.plot(pen=W.pen("#4cc9f0", 2))
        self.c_v = self.p_v.plot(pen=W.pen("#c77dff", 1.6))
        self.c_u = self.p_u.plot(pen=W.pen("#ffb703", 1.6), stepMode=None)
        right.addWidget(self.glw)

        bottom = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.qbars = W.QBars()
        bottom.addWidget(self.qbars)
        self.p_rew = W.make_plot("Nagroda w epizodzie (narastająco)", None, "czas [s]", legend=True)
        rp = self.p_rew.getPlotItem()
        self.c_r = {
            "ret": rp.plot(pen=W.pen("#ffffff", 2), name="zwrot"),
            "r_goal": rp.plot(pen=W.pen("#80ed99", 1.5), name="bonus za strefę"),
            "r_error": rp.plot(pen=W.pen("#ef476f", 1.5), name="kara za błąd"),
            "r_energy": rp.plot(pen=W.pen("#ffb703", 1.5), name="kara za energię"),
            "r_fail": rp.plot(pen=W.pen("#ff006e", 1.5, "dash"), name="kara za porażkę"),
        }
        bottom.addWidget(self.p_rew)
        bottom.setSizes([300, 500])
        right.addWidget(bottom)
        right.setSizes([300, 380, 230])
        split.addWidget(right)
        split.setSizes([320, 300, 900])
        split.setStretchFactor(2, 1)

    # ------------------------------------------------------------ parametry
    def cfg(self):
        return core.TrainConfig(
            episodes=self.p_episodes.value(), alpha=self.p_alpha.value(), gamma=self.p_gamma.value(),
            eps_end=self.p_eps_end.value(), eps_decay_frac=self.p_decay.value(), seed=self.p_seed.value(),
            eval_episodes=self.p_eval.value(), wind_std=self.p_wind.value(), alpha_u=self.p_alpha_u.value())

    def _set_params(self, c):
        self.p_episodes.setValue(c.episodes)
        self.p_alpha.setValue(c.alpha)
        self.p_gamma.setValue(c.gamma)
        self.p_eps_end.setValue(c.eps_end)
        self.p_decay.setValue(c.eps_decay_frac)
        self.p_seed.setValue(c.seed)
        self.p_eval.setValue(c.eval_episodes)
        self.p_wind.setValue(c.wind_std)
        self.p_alpha_u.setValue(c.alpha_u)

    def _reference(self, cfg):
        L = self.state.loaded
        if L is not None and L.returns is not None and cfg == L.cfg:
            return L.returns, f"wczytany {L.label}"
        ref, path = core.reference_returns_for(cfg)
        if ref is not None and len(ref) == cfg.episodes:
            return ref, f"results/{path.name}"
        return None, None

    def _eval_reference(self, cfg):
        L = self.state.loaded
        if L is not None and cfg == L.cfg and L.eval_csv is not None:
            rows = core.read_csv_rows(L.eval_csv)
            if rows:
                return rows[0], L.eval_csv.name
        row, path = core.reference_eval_for(cfg)
        return (row, f"results/{path.name}") if row else (None, None)

    def _on_params_changed(self, *_):
        cfg = self.cfg()
        ref, label = self._reference(cfg)
        lines = []
        if cfg.is_script_default():
            lines.append(f"<span style='color:{W.TARGET}'>✓ Ustawienia = domyślne train_qlearning.py "
                         f"--seed {cfg.seed}</span>")
        else:
            diff = cfg.differences(core.TrainConfig(seed=cfg.seed))
            lines.append(f"Zmienione względem skryptu: <b>{', '.join(diff)}</b>. "
                         "Środowisko i algorytm nadal są te z src/.")
        if ref is not None:
            lines.append(f"Każdy epizod zostanie porównany ze wzorcem: <b>{label}</b>.")
        else:
            lines.append("Brak zapisanego wzorca dla tych ustawień — nowy eksperyment.")
        self.l_cfg.setText("<br>".join(lines))
        self.p_goto.setMaximum(cfg.episodes)
        if self.trainer is None:
            self._draw_ref_curve(cfg)
            self.p_curve.setXRange(0, cfg.episodes, padding=0.01)

    def _on_loaded(self, src):
        self.b_from_loaded.setEnabled(src is not None)
        self._on_params_changed()

    def _lock(self, locked):
        for p in self.params + [self.b_defaults, self.b_from_loaded]:
            p.setEnabled(not locked)
        if not locked:
            self.b_from_loaded.setEnabled(self.state.loaded is not None)

    # ------------------------------------------------------------ sterowanie
    def _ensure_trainer(self):
        if self.trainer is None:
            cfg = self.cfg()
            self.trainer = core.Trainer(cfg)
            self.ref, self.ref_label = self._reference(cfg)
            self.checked, self.mismatch = 0, None
            self.eval_gen, self.eval_traces, self.eval_summary = None, [], None
            self.eval_ref_row, self.eval_ref_label = self._eval_reference(cfg)
            self.progress.setMaximum(cfg.episodes)
            self._lock(True)
            self._draw_ref_curve(cfg)
            self.state.set_trainer(self.trainer)
            self.b_save.setEnabled(False)
            self.l_eval.setText("Ocena nastąpi po zakończeniu uczenia.")

    def _toggle(self):
        if self.trainer is not None and self.trainer.finished:
            return
        self._ensure_trainer()
        self.running = not self.running
        self.last_t = time.perf_counter()
        self.acc = 0.0
        self._update_buttons()

    def _single_step(self):
        self._ensure_trainer()
        self.running = False
        self.stop_at = None
        if self.trainer.step():
            self._after_episodes()
        self._update_buttons()
        self._render(force=True)

    def _reset(self):
        self.running = False
        self.trainer = None
        self.stop_at = None
        self.eval_gen = None
        self.state.set_trainer(None)
        self._lock(False)
        for c in (self.c_ret, self.c_avg, self.c_z, self.c_v, self.c_u, *self.c_r.values()):
            c.setData([], [])
        self.c_eps.setData([], [])
        self.progress.setValue(0)
        self.l_match.setText("")
        self.l_eval.setText("Po zakończeniu uczenia agent jest oceniany zachłannie na epizodach 1000+, "
                            "dokładnie jak w skrypcie.")
        self.b_save.setEnabled(False)
        self._shown_trace = None
        self._on_params_changed()
        self._update_buttons()
        self._render(force=True)

    def _goto(self):
        target = self.p_goto.value() - 1  # indeks epizodu
        if self.trainer is not None and (self.trainer.ep > target or
                                         (self.trainer.ep == target and self.trainer.trace is not None)):
            self._reset()  # cofnięcie = powtórzenie od początku (uczenie jest deterministyczne)
        self._ensure_trainer()
        self.stop_at = target
        self.running = True
        self.last_t = time.perf_counter()
        self._update_buttons()

    def _update_buttons(self):
        fin = self.trainer is not None and self.trainer.finished
        self.b_start.setText("⏸ Pauza" if self.running else ("✓ Zakończono" if fin else "▶ Start"))
        self.b_start.setEnabled(not fin)
        self.b_step.setEnabled(not self.running and not fin)
        self.b_goto.setEnabled(not fin or True)

    # --------------------------------------------------------------- pętla
    def _tick(self):
        now = time.perf_counter()
        dt, self.last_t = now - self.last_t, now
        tr = self.trainer
        if self.eval_gen is not None:
            self._eval_chunk()
        elif self.running and tr is not None and not tr.finished:
            speed = self.speed.currentData()
            if self.stop_at is not None:
                tr.run_for(0.013, stop_at_episode=self.stop_at)
                if tr.ep >= self.stop_at and tr.trace is None:
                    self.stop_at = None
                    self.speed.setCurrentText("1× (czas rzecz.)")
                    self.acc = 0.0
            elif math.isinf(speed):
                tr.run_for(0.013)
            elif now >= self.hold_until:
                self.acc += dt * speed / tr.env.dt
                n = int(self.acc)
                self.acc = min(self.acc - n, 1.0)
                for _ in range(n):
                    if tr.step():
                        if speed <= 2:
                            self.hold_until = now + 0.7  # chwila na zobaczenie końca epizodu
                            self.acc = 0.0
                            break
                    if time.perf_counter() - now > 0.013:
                        break
            self._after_episodes()
        if self.isVisible():
            self._render()

    def _after_episodes(self):
        tr = self.trainer
        if tr is None:
            return
        if self.ref is not None:
            for i in range(self.checked, len(tr.returns)):
                if i < len(self.ref) and abs(tr.returns[i] - self.ref[i]) > 1e-9 and self.mismatch is None:
                    self.mismatch = i
            self.checked = len(tr.returns)
        if tr.finished and self.eval_gen is None and self.eval_summary is None:
            self.running = False
            self.stop_at = None
            c = tr.cfg
            self.eval_traces = []
            self.eval_gen = core.evaluate_iter(tr.eval_agent(), c.eval_episodes, c.wind_std, c.alpha_u)
            self.l_eval.setText("Ocena w toku…")
            self._update_buttons()

    def _eval_chunk(self):
        t0 = time.perf_counter()
        try:
            while time.perf_counter() - t0 < 0.013:
                self.eval_traces.append(next(self.eval_gen))
        except StopIteration:
            self.eval_gen = None
            self._eval_done()
            return
        self.l_eval.setText(f"Ocena w toku… {len(self.eval_traces)}/{self.trainer.cfg.eval_episodes}")

    def _eval_done(self):
        tr = self.trainer
        s = core.summarize_traces(self.eval_traces)
        self.eval_summary = {k: v for k, v in s.items() if k != "end_reasons"}
        txt = (f"<b>zwrot {s['mean_return']:.1f} ± {s['std_return']:.1f}</b> · sukces {s['success_rate']:.0%} · "
               f"porażki {s['failure_rate']:.0%} · w strefie {s['mean_zone_fraction']:.0%} · "
               f"energia {s['mean_energy_used']:.2f}<br><span style='color:{W.MUTED}'>{s['end_reasons']}</span>")
        if self.eval_ref_row is not None:
            ok, diffs = core.compare_summary(self.eval_summary, self.eval_ref_row)
            if ok:
                txt += f"<br><span style='color:{W.TARGET}'>✓ identyczne z {self.eval_ref_label}</span>"
            else:
                txt += f"<br><span style='color:{W.DANGER}'>✗ różni się od {self.eval_ref_label}: " \
                       f"{'; '.join(diffs)}</span>"
        self.l_eval.setText(txt)
        self.b_save.setEnabled(True)
        c = tr.cfg
        src = core.QSource(f"uczenie w aplikacji (ziarno {c.seed}, {c.episodes} ep.)", c, False,
                           tr.agent.q.copy(), np.array(tr.returns), None, tr)
        self.state.set_q_source(src)
        self._update_buttons()
        self._render(force=True)

    def _save(self):
        try:
            d = core.save_run(self.trainer, self.eval_summary)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Zapis", f"Nie udało się zapisać: {e}")
            return
        QtWidgets.QMessageBox.information(
            self, "Zapisano", f"Zapisano przebieg w:\n{d}\n\nMożna go wczytać przyciskiem "
                              "„Wczytaj…” i powtórzyć z porównaniem epizod po epizodzie.")

    # ------------------------------------------------------------ rysowanie
    def _draw_ref_curve(self, cfg):
        ref, _ = self._reference(cfg)
        if ref is None and self.state.loaded is not None and self.state.loaded.returns is not None:
            ref = self.state.loaded.returns  # sam podgląd krzywej wczytanego przebiegu
        if ref is not None and len(ref) >= 100:
            avg = np.convolve(ref, np.ones(100) / 100, mode="valid")
            self.c_ref.setData(np.arange(99, len(ref)) + 1, avg)
        else:
            self.c_ref.setData([], [])

    def _render(self, force=False):
        tr = self.trainer
        now = time.perf_counter()
        if tr is None:
            self.l_status.setText("epizod –\nkrok –\nε –")
            self.l_match.setText("")
            self.drone.set_drones([{"label": "Q-learning", "color": core.AGENT_COLORS["Q-learning"],
                                    "z": 5.0, "u": 0.5, "b": 1.0, "v": 0.0, "wind": 0.0}])
            self.l_info.setText("Naciśnij ▶ Start, aby rozpocząć uczenie.")
            self.qbars.set_values(None, -1)
            return
        fast = self.stop_at is not None or math.isinf(self.speed.currentData()) and self.running
        trace = tr.last_trace if (fast or tr.trace is None) else tr.trace
        if trace is None:
            trace = tr.trace
        # status
        c = tr.cfg
        sps = tr.total_steps / tr.compute_time if tr.compute_time > 0 else 0
        cur = tr.ep + (1 if tr.trace is not None else 0)
        self.l_status.setText(
            f"epizod   {min(cur, c.episodes):>6d} / {c.episodes}\n"
            f"ε        {tr.agent.epsilon:>6.3f}\n"
            f"kroki    {tr.total_steps:>9,d}".replace(",", " ") + "\n"
            f"obliczenia {tr.compute_time:5.0f} s  ({sps / 1000:.0f} tys. kroków/s)"
            + ("\n⏩ przewijanie do epizodu " + str(self.stop_at + 1) if self.stop_at is not None else ""))
        self.progress.setValue(len(tr.returns))
        # zgodność
        if self.ref is not None:
            n = min(self.checked, len(self.ref))
            if self.mismatch is None:
                self.l_match.setText(f"<span style='color:{W.TARGET}'>✓ {n} / {len(self.ref)} epizodów — "
                                     f"zwrot identyczny ze wzorcem</span><br>{self.ref_label}")
            else:
                self.l_match.setText(f"<span style='color:{W.DANGER}'>✗ pierwsza różnica w epizodzie "
                                     f"{self.mismatch + 1}</span><br>{self.ref_label}")
        else:
            self.l_match.setText("Brak wzorca dla tych ustawień (nowy eksperyment).")
        # krzywa uczenia (co 150 ms)
        if force or now - self._last_curve > 0.15:
            self._last_curve = now
            r = np.asarray(tr.returns)
            x = np.arange(1, len(r) + 1)
            self.c_ret.setData(x, r)
            if len(r) >= 100:
                cs = np.cumsum(np.insert(r, 0, 0.0))
                self.c_avg.setData(x[99:], (cs[100:] - cs[:-100]) / 100)
            else:
                self.c_avg.setData([], [])
            self.c_eps.setData(x, np.asarray(tr.epsilons))
            self.ep_marker.setValue(len(r))
            self.p_curve.setXRange(0, c.episodes, padding=0.01)
        # epizod
        if trace is None:
            return
        changed = trace is not self._shown_trace or len(trace) != self._shown_len
        if changed or force:
            self._shown_trace, self._shown_len = trace, len(trace)
            a = trace.arrays()
            self.c_z.setData(a["t"], a["z"])
            self.c_v.setData(a["t"], a["v"])
            self.c_u.setData(a["t"], a["u"])
            for k, cur_c in self.c_r.items():
                if k == "ret":
                    cur_c.setData(a["t"], a["ret"])
                else:
                    cur_c.setData(a["t"], np.concatenate([[0.0], np.cumsum(a[k][1:])]))
            label = f"Epizod {trace.label.split()[-1]}" + (" (ostatni ukończony)" if trace is tr.last_trace and fast else "")
            self.p_z.setTitle(label, color=W.FG, size="10pt")
            i = len(trace) - 1
            d = W.drone_from_trace(trace, i, "Q-learning", core.AGENT_COLORS["Q-learning"])
            self.drone.set_drones([d])
            if i > 0:
                qv, st = trace.q[i - 1], trace.state[i - 1]
                act = int(a["action"][i])
                self.qbars.set_values(qv, act, st)
                greedy = qv is not None and qv[act] == qv.max()
                kind = "zachłanna (max Q)" if greedy else "losowa — eksploracja ε"
                self.l_info.setText(
                    f"{trace.label} · krok {i} · ziarno epizodu {trace.seed}\n"
                    f"z={a['z'][i]:.2f} m  e={a['z'][i] - 5:+.2f}  v={a['v'][i]:+.2f}  u={a['u'][i]:.2f}  "
                    f"b={a['b'][i]:.3f}  wiatr={a['wind'][i]:+.2f}\n"
                    f"akcja: {W.ACTION_NAMES[act]} · {kind}\n"
                    f"r={a['reward'][i]:+.3f} (błąd {a['r_error'][i]:+.3f}, energia {a['r_energy'][i]:+.3f}, "
                    f"cel {a['r_goal'][i]:+.0f}, porażka {a['r_fail'][i]:+.0f}) · zwrot {a['ret'][i]:.1f}")
            else:
                self.qbars.set_values(None, -1)
                self.l_info.setText(f"{trace.label} · start z wysokości {a['z'][0]:.2f} m")
