"""Wizualizacja projektu rl-drone-control.

Uruchomienie (z katalogu głównego repozytorium):
    pip install -r requirements-viz.txt
    python viz/app.py

Zakładki:
    Trening      — uczenie Q-learning na żywo, 1:1 z experiments/train_qlearning.py
    Ocena        — porównanie agentów na epizodach 1000+ i odtwarzacz epizodów (1:1 z run_baselines.py)
    Tablica Q    — wyuczona strategia i wartości stanów (także na żywo w trakcie uczenia)
    Piaskownica  — swobodny lot, wiatr zmieniany w locie, ręczne podmuchy, sterowanie z klawiatury
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pyqtgraph as pg  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

pg.setConfigOptions(antialias=True, imageAxisOrder="row-major", background="#15171c", foreground="#c8ccd4")

import core  # noqa: E402
import widgets as W  # noqa: E402
from state import AppState  # noqa: E402
from tab_eval import EvalTab  # noqa: E402
from tab_qtable import QTableTab  # noqa: E402
from tab_sandbox import SandboxTab  # noqa: E402
from tab_training import TrainingTab  # noqa: E402

STYLE = f"""
QWidget {{ background: {W.BG}; color: {W.FG}; font-size: 10pt; }}
QTabWidget::pane {{ border: 1px solid #2a2e37; border-radius: 6px; top: -1px; }}
QTabBar::tab {{ background: {W.PANEL}; padding: 8px 18px; border: 1px solid #2a2e37; border-bottom: none;
               border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; color: {W.MUTED}; }}
QTabBar::tab:selected {{ background: {W.BG}; color: #ffffff; font-weight: 600; }}
QPushButton {{ background: #262a33; border: 1px solid #353a45; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ background: #2f3440; }}
QPushButton:disabled {{ color: #555b66; background: #1d2027; }}
QPushButton#primary {{ background: #1f6f8b; border-color: #2a8fb3; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: #2585a6; }}
QPushButton#primary:disabled {{ background: #1f3a44; color: #8aa; }}
QSpinBox, QDoubleSpinBox, QComboBox {{ background: #1d2027; border: 1px solid #353a45; border-radius: 5px;
               padding: 3px 6px; min-height: 20px; }}
QComboBox QAbstractItemView {{ background: #1d2027; selection-background-color: #1f6f8b; }}
QTableWidget {{ background: {W.PANEL}; gridline-color: #2a2e37; border: 1px solid #2a2e37; border-radius: 6px; }}
QHeaderView::section {{ background: #22252d; color: {W.MUTED}; border: none; padding: 5px; font-weight: 600; }}
QProgressBar {{ background: #1d2027; border: 1px solid #2a2e37; border-radius: 3px; text-align: center; }}
QProgressBar::chunk {{ background: #4cc9f0; border-radius: 3px; }}
QSlider::groove:horizontal {{ height: 4px; background: #2a2e37; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #4cc9f0; width: 14px; margin: -6px 0; border-radius: 7px; }}
QLabel#mono {{ font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 9pt; color: #dfe3ea; }}
QSplitter::handle {{ background: {W.BG}; }}
QToolBar {{ background: {W.PANEL}; border-bottom: 1px solid #2a2e37; spacing: 8px; padding: 4px; }}
QStatusBar {{ background: {W.PANEL}; color: {W.MUTED}; }}
QScrollArea {{ background: {W.BG}; }}
QCheckBox::indicator {{ width: 14px; height: 14px; }}
"""


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("rl-drone-control — wizualizacja")
        self.resize(1600, 960)
        self.state = AppState()

        tb = self.addToolBar("Pliki")
        tb.setMovable(False)
        act = QtGui.QAction("📂 Wczytaj tablicę Q / przebieg…", self)
        act.triggered.connect(self.load_dialog)
        tb.addAction(act)
        act2 = QtGui.QAction("📁 Wczytaj katalog przebiegu (results/viz)…", self)
        act2.triggered.connect(self.load_dir_dialog)
        tb.addAction(act2)
        self.l_src = QtWidgets.QLabel()
        self.l_src.setStyleSheet(f"color:{W.MUTED}; padding-left:12px;")
        tb.addWidget(self.l_src)

        self.tabs = QtWidgets.QTabWidget()
        self.training = TrainingTab(self.state)
        self.eval = EvalTab(self.state)
        self.qtable = QTableTab(self.state)
        self.sandbox = SandboxTab(self.state)
        self.tabs.addTab(self.training, "Trening")
        self.tabs.addTab(self.eval, "Ocena i porównanie")
        self.tabs.addTab(self.qtable, "Tablica Q")
        self.tabs.addTab(self.sandbox, "Piaskownica")
        self.setCentralWidget(self.tabs)
        self.statusBar().showMessage(f"Projekt: {core.ROOT}   ·   kod środowiska i agentów: {core.SRC}")
        self.state.q_source_changed.connect(self._on_source)
        self._autoload()

    def _on_source(self, src):
        self.l_src.setText(f"aktywna tablica Q: {src.label}" if src else "aktywna tablica Q: brak")

    def _autoload(self):
        files = sorted(core.RESULTS.glob("qtable_seed*.npy"))
        if files:
            try:
                self.state.set_loaded(core.load_q_source(files[0]))
                return
            except Exception:  # noqa: BLE001
                pass
        self._on_source(None)

    def _load(self, path):
        try:
            src = core.load_q_source(path)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Wczytywanie", f"Nie udało się wczytać:\n{e}")
            return
        self.state.set_loaded(src)

    def load_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Wczytaj tablicę Q", str(core.RESULTS), "Tablica Q (qtable*.npy);;Pliki numpy (*.npy)")
        if path:
            self._load(path)

    def load_dir_dialog(self):
        start = core.RUNS_DIR if core.RUNS_DIR.exists() else core.RESULTS
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Katalog przebiegu", str(start))
        if path:
            self._load(path)


class KeyFilter(QtCore.QObject):
    """Strzałki trafiają do piaskownicy w trybie ręcznym, niezależnie od fokusu."""

    def __init__(self, sandbox):
        super().__init__()
        self.sandbox = sandbox

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
            if self.sandbox.handle_key(ev, t == QtCore.QEvent.KeyPress):
                return True
        return False


def _fix_qt_plugin_path():
    """Wskazuje Qt folder wtyczek PySide6 wprost.

    Na Windowsie Qt nie znajduje sam wtyczki "windows", gdy ścieżka do .venv
    zawiera znaki spoza ASCII (np. „Uczenie się ze wzmocnieniem”).
    """
    import PySide6
    base = os.path.dirname(os.path.abspath(PySide6.__file__))
    for plugins in (os.path.join(base, "plugins"), os.path.join(base, "Qt", "plugins")):  # Windows / Linux
        if not os.path.isdir(os.path.join(plugins, "platforms")):
            continue
        os.environ.setdefault("QT_PLUGIN_PATH", plugins)
        os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", os.path.join(plugins, "platforms"))
        QtCore.QCoreApplication.setLibraryPaths([plugins])
        return


def main():
    _fix_qt_plugin_path()
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    win = MainWindow()
    kf = KeyFilter(win.sandbox)
    app.installEventFilter(kf)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
