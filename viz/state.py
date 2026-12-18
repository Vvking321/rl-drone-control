"""Stan aplikacji współdzielony przez zakładki."""

from PySide6 import QtCore


class AppState(QtCore.QObject):
    # aktywna tablica Q (do oceny, piaskownicy i podglądu tablicy)
    q_source_changed = QtCore.Signal(object)
    # wczytany przebieg/plik (wzorzec dla zakładki Trening)
    loaded_changed = QtCore.Signal(object)
    # uczenie w zakładce Trening (podgląd tablicy Q na żywo)
    trainer_changed = QtCore.Signal(object)

    def __init__(self):
        super().__init__()
        self.q_source = None
        self.loaded = None
        self.trainer = None

    def set_q_source(self, src):
        self.q_source = src
        self.q_source_changed.emit(src)

    def set_loaded(self, src):
        self.loaded = src
        self.loaded_changed.emit(src)
        self.set_q_source(src)

    def set_trainer(self, tr):
        self.trainer = tr
        self.trainer_changed.emit(tr)
