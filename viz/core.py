"""Logika wizualizacji bez GUI.

Ten moduł NIE zawiera własnej fizyki ani własnego algorytmu uczenia.
Importuje bez zmian kod projektu z katalogu src/:
    env.DroneAltitudeEnv, agents.baselines, agents.qlearning, evaluate.summarize
i odtwarza krok po kroku dokładnie te same pętle co skrypty:
    experiments/train_qlearning.py  (uczenie + ocena agenta Q-learning),
    experiments/run_baselines.py    (ocena agentów bazowych).

Różnica jest tylko jedna: przy okazji każdego kroku zapisywany jest przebieg
(wysokość, prędkość, ciąg, wiatr, akcja, składniki nagrody, wartości Q),
żeby można go było narysować. Zapis jedynie odczytuje stan środowiska i agenta,
nie korzysta z ich generatorów losowych, więc nie zmienia wyników.
Zgodność sprawdza skrypt viz/sprawdz_zgodnosc.py.
"""

import copy
import csv
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
RESULTS = ROOT / "results"
RUNS_DIR = RESULTS / "viz"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from env import DroneAltitudeEnv  # noqa: E402
from agents.baselines import PIDAgent, RandomAgent, ThresholdAgent  # noqa: E402
from agents.qlearning import QLearningAgent  # noqa: E402
from evaluate import SUCCESS_ZONE_FRACTION, summarize  # noqa: E402

# Ziarna jak w skryptach: ocena 1000+, uczenie 10_000 + seed * 100_000.
EVAL_SEED_START = 1000


def train_seed_base(seed):
    return 10_000 + seed * 100_000


# --------------------------------------------------------------------------
# Konfiguracja eksperymentu
# --------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Parametry uczenia. Wartości domyślne = domyślne argumenty train_qlearning.py
    oraz domyślne parametry DroneAltitudeEnv (wiatr, waga energii)."""
    episodes: int = 10000
    alpha: float = 0.1
    gamma: float = 0.99
    eps_end: float = 0.05
    eps_decay_frac: float = 0.7
    seed: int = 0
    eval_episodes: int = 100
    wind_std: float = 0.5
    alpha_u: float = 0.1

    def is_script_default(self):
        """Czy (poza ziarnem) to dokładnie ustawienia, z którymi działa skrypt bez argumentów."""
        ref = TrainConfig(seed=self.seed)
        return all(getattr(self, f.name) == getattr(ref, f.name) for f in fields(self))

    def differences(self, other):
        return [f.name for f in fields(self) if getattr(self, f.name) != getattr(other, f.name)]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def make_env(wind_std=0.5, alpha_u=0.1, max_steps=400):
    """Środowisko projektu. Waga energii to publiczny atrybut env (eksperyment E6)."""
    env = DroneAltitudeEnv(wind_std=wind_std, max_steps=max_steps)
    env.alpha_u = alpha_u
    return env


# --------------------------------------------------------------------------
# Zapis przebiegu epizodu
# --------------------------------------------------------------------------

class Trace:
    """Przebieg jednego epizodu. Element 0 to stan po reset(), kolejne po każdym kroku."""

    KEYS = ("t", "z", "v", "u", "b", "wind", "action", "reward",
            "r_error", "r_energy", "r_goal", "r_fail", "ret")

    def __init__(self, env, obs, info, seed, label=""):
        self.seed = seed
        self.label = label
        self.cols = {k: [] for k in self.KEYS}
        self.q = []        # wartości Q trzech akcji w chwili wyboru akcji (tylko Q-learning)
        self.state = []    # indeksy stanu po dyskretyzacji (tylko Q-learning)
        self.gusts = []    # kroki, w których w piaskownicy dodano ręczny podmuch
        self.total = 0.0
        self.in_zone = 0
        self.steps = 0
        self.reason = None
        self.done = False
        self.terminated = False
        self.metrics = None
        self.last_obs = obs
        self._row(0.0, info["z"], env.v, env.u, env.b, math.nan, -1, math.nan,
                  math.nan, math.nan, math.nan, math.nan, 0.0)
        self._arrays = None

    def _row(self, *vals):
        for k, v in zip(self.KEYS, vals):
            self.cols[k].append(v)

    def add(self, env, action, reward, obs, terminated, truncated, info, qvals=None, state=None):
        # Składniki nagrody liczone tymi samymi wzorami co w env.step (stan po kroku).
        e = env.z - env.z_ref
        in_goal = abs(e) <= env.eps_e and abs(env.v) <= env.eps_v
        r_error = -env.alpha_e * abs(e) / env.e_max
        r_energy = -env.alpha_u * env.u
        r_goal = env.r_goal if in_goal else 0.0
        r_fail = -env.r_fail if terminated else 0.0
        self.total += reward               # ta sama kolejność sumowania co w skryptach
        self.steps += 1
        self.in_zone += int(info["in_zone"])
        self._row(self.steps * env.dt, info["z"], env.v, env.u, env.b, info["wind"], int(action),
                  reward, r_error, r_energy, r_goal, r_fail, self.total)
        self.q.append(qvals)
        self.state.append(state)
        self.last_obs = obs
        self._arrays = None
        if terminated or truncated:
            self.done = True
            self.terminated = bool(terminated)
            self.reason = info["reason"]
            zone_fraction = self.in_zone / self.steps
            # Identycznie jak evaluate.run_episode
            self.metrics = {
                "return": self.total,
                "steps": self.steps,
                "failure": bool(terminated),
                "reason": info["reason"],
                "zone_fraction": zone_fraction,
                "energy_used": 1.0 - float(obs[2]),
                "success": (not terminated) and zone_fraction >= SUCCESS_ZONE_FRACTION,
            }

    def arrays(self):
        if self._arrays is None:
            self._arrays = {k: np.asarray(v, dtype=float) for k, v in self.cols.items()}
        return self._arrays

    def __len__(self):
        return len(self.cols["t"])


def q_info(agent, obs):
    """Odczyt (bez skutków ubocznych) stanu po dyskretyzacji i wartości Q."""
    if isinstance(agent, QLearningAgent):
        s = agent.discretize(obs)
        return agent.q[s].copy(), s
    return None, None


def run_recorded_episode(env, agent, seed, label=""):
    """Odpowiednik evaluate.run_episode z zapisem pełnego przebiegu."""
    obs, info = env.reset(seed=seed)
    agent.reset()
    tr = Trace(env, obs, info, seed, label)
    while True:
        qv, st = q_info(agent, obs)
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        tr.add(env, action, reward, obs, terminated, truncated, info, qv, st)
        if terminated or truncated:
            return tr


# --------------------------------------------------------------------------
# Uczenie krok po kroku (= experiments/train_qlearning.py: train)
# --------------------------------------------------------------------------

class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.agent = QLearningAgent(alpha=cfg.alpha, gamma=cfg.gamma, seed=cfg.seed)
        self.env = make_env(cfg.wind_std, cfg.alpha_u)
        self.seed_base = train_seed_base(cfg.seed)
        self.decay_episodes = max(1, int(cfg.episodes * cfg.eps_decay_frac))
        self.eps_start = 1.0
        self.returns = []
        self.epsilons = []
        self.ep = 0                 # indeks bieżącego (lub następnego) epizodu
        self.obs = None
        self.trace = None           # bieżący epizod
        self.last_trace = None      # ostatni ukończony epizod
        self.finished = cfg.episodes <= 0
        self.total_steps = 0
        self.compute_time = 0.0
        self.snapshot = None        # kopia agenta po uczeniu (stan generatora jak w skrypcie)

    def _start_episode(self):
        a, c = self.agent, self.cfg
        a.epsilon = max(c.eps_end, self.eps_start - (self.eps_start - c.eps_end) * self.ep / self.decay_episodes)
        self.obs, info = self.env.reset(seed=self.seed_base + self.ep)
        self.trace = Trace(self.env, self.obs, info, self.seed_base + self.ep, f"epizod {self.ep + 1}")

    def step(self):
        """Jeden krok uczenia. Zwraca True, jeśli właśnie zakończył się epizod."""
        if self.finished:
            return False
        if self.trace is None:
            self._start_episode()
        a, obs = self.agent, self.obs
        qv, st = q_info(a, obs)
        action = a.act(obs)
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        a.update(obs, action, reward, next_obs, terminated)
        self.trace.add(self.env, action, reward, next_obs, terminated, truncated, info, qv, st)
        self.obs = next_obs
        self.total_steps += 1
        if terminated or truncated:
            self.returns.append(self.trace.total)
            self.epsilons.append(a.epsilon)
            self.last_trace = self.trace
            self.trace = None
            self.ep += 1
            if self.ep >= self.cfg.episodes:
                self.finished = True
                a.training = False
                self.snapshot = copy.deepcopy(a)
            return True
        return False

    def run_for(self, seconds, max_steps=None, stop_at_episode=None):
        """Wykonuje kroki przez zadany czas. Zwraca liczbę ukończonych epizodów."""
        t0 = time.perf_counter()
        done_eps, n = 0, 0
        while not self.finished:
            if stop_at_episode is not None and self.ep >= stop_at_episode and self.trace is None:
                break
            done_eps += self.step()
            n += 1
            if max_steps is not None and n >= max_steps:
                break
            if (n & 63) == 0 and time.perf_counter() - t0 >= seconds:
                break
        self.compute_time += time.perf_counter() - t0
        return done_eps

    def eval_agent(self):
        """Agent do oceny: kopia stanu z końca uczenia (jak w skrypcie: training=False)."""
        src = self.snapshot if self.snapshot is not None else self.agent
        ag = copy.deepcopy(src)
        ag.training = False
        return ag


# --------------------------------------------------------------------------
# Źródło tablicy Q (wytrenowana w aplikacji albo wczytana z pliku)
# --------------------------------------------------------------------------

@dataclass
class QSource:
    label: str
    cfg: TrainConfig
    cfg_assumed: bool              # konfiguracja odgadnięta z nazwy pliku (wyniki skryptu)
    q: np.ndarray
    returns: np.ndarray = None
    eval_csv: Path = None          # wzorzec wyników oceny (jeśli istnieje)
    trainer: Trainer = None        # gdy tablica pochodzi z uczenia w aplikacji

    def make_agent(self):
        if self.trainer is not None:
            return self.trainer.eval_agent()
        ag = QLearningAgent(alpha=self.cfg.alpha, gamma=self.cfg.gamma, seed=self.cfg.seed)
        if ag.q.shape != self.q.shape:
            raise ValueError(f"Kształt tablicy Q {self.q.shape} nie pasuje do agenta {ag.q.shape}")
        ag.q = self.q.copy()
        ag.training = False
        return ag


def q_shape():
    return QLearningAgent().q.shape


def load_q_source(path):
    """Wczytuje tablicę Q: plik qtable_*.npy z results/ albo katalog przebiegu z results/viz/."""
    path = Path(path)
    if path.is_dir():
        cfg_path = path / "config.json"
        if not cfg_path.exists():
            raise ValueError("W katalogu nie ma pliku config.json")
        cfg = TrainConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        q = np.load(path / "qtable.npy")
        ret = np.load(path / "returns.npy") if (path / "returns.npy").exists() else None
        ev = path / "eval.csv"
        return QSource(f"przebieg {path.name}", cfg, False, q, ret, ev if ev.exists() else None)
    if path.suffix != ".npy":
        raise ValueError("Wybierz plik qtable_*.npy albo katalog przebiegu")
    if path.name.startswith("qlearning_returns_"):
        path = path.with_name(path.name.replace("qlearning_returns_", "qtable_"))
    q = np.load(path)
    if q.shape != q_shape():
        raise ValueError(f"To nie wygląda na tablicę Q projektu (kształt {q.shape}, oczekiwano {q_shape()})")
    tag = path.stem.replace("qtable_", "")
    m = re.search(r"seed(\d+)", tag)
    seed = int(m.group(1)) if m else 0
    ret_path = path.with_name(f"qlearning_returns_{tag}.npy")
    ev = path.with_name(f"qlearning_eval_{tag}.csv")
    ret = np.load(ret_path) if ret_path.exists() else None
    cfg = TrainConfig(seed=seed)
    if ret is not None:
        cfg.episodes = len(ret)
    return QSource(f"{path.name} (results/)", cfg, True, q, ret, ev if ev.exists() else None)


def save_run(trainer: Trainer, eval_summary=None, out_dir=RUNS_DIR):
    """Zapisuje przebieg uczenia z aplikacji do results/viz/<nazwa>/ (nie nadpisuje wyników skryptów)."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = Path(out_dir) / f"run_{stamp}_seed{trainer.cfg.seed}"
    d.mkdir(parents=True, exist_ok=False)
    (d / "config.json").write_text(json.dumps(trainer.cfg.to_dict(), indent=2), encoding="utf-8")
    np.save(d / "qtable.npy", trainer.agent.q)
    np.save(d / "returns.npy", np.array(trainer.returns))
    if eval_summary is not None:
        with open(d / "eval.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["agent", "seed", *eval_summary.keys()])
            w.writeheader()
            w.writerow({"agent": "Q-learning", "seed": trainer.cfg.seed, **eval_summary})
    return d


# --------------------------------------------------------------------------
# Ocena (= run_baselines.py i część oceny z train_qlearning.py)
# --------------------------------------------------------------------------

AGENT_COLORS = {
    "Q-learning": "#4cc9f0",
    "PID": "#80ed99",
    "progowy": "#ffb703",
    "losowy": "#ef476f",
    "ręcznie": "#c77dff",
}

SUMMARY_KEYS = ["mean_return", "std_return", "success_rate", "failure_rate",
                "mean_zone_fraction", "mean_energy_used", "mean_steps"]


def baseline_agents():
    """Ci sami agenci i w tej samej kolejności co w run_baselines.py."""
    return [RandomAgent(seed=0), ThresholdAgent(), PIDAgent()]


def evaluate_iter(agent, n_episodes, wind_std=0.5, alpha_u=0.1):
    """Generator: ocenia agenta na epizodach 1000..1000+n-1, zwraca kolejne przebiegi.
    Jedna instancja agenta przez wszystkie epizody, jak w skryptach."""
    env = make_env(wind_std, alpha_u)
    for s in range(EVAL_SEED_START, EVAL_SEED_START + n_episodes):
        yield run_recorded_episode(env, agent, s, agent.name)


def summarize_traces(traces):
    s = summarize([t.metrics for t in traces])
    reasons = {}
    for t in traces:
        reasons[t.reason] = reasons.get(t.reason, 0) + 1
    s["end_reasons"] = "; ".join(f"{k}: {v}" for k, v in sorted(reasons.items()))
    return s


def read_csv_rows(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def compare_summary(summary, ref_row, rel=1e-9):
    """Porównuje metryki z wierszem CSV. Zwraca (zgodne, lista różnic)."""
    diffs = []
    for k in SUMMARY_KEYS:
        if k not in ref_row:
            continue
        a, b = float(summary[k]), float(ref_row[k])
        if not math.isclose(a, b, rel_tol=rel, abs_tol=1e-12):
            diffs.append(f"{k}: {a:.6g} ≠ {b:.6g}")
    return not diffs, diffs


def baseline_reference(name):
    for row in read_csv_rows(RESULTS / "baselines.csv"):
        if row.get("agent") == name:
            return row
    return None


def reference_returns_for(cfg: TrainConfig):
    """Zapisane zwroty z uczenia skryptem dla tej konfiguracji (jeśli są i konfiguracja domyślna)."""
    if not cfg.is_script_default():
        return None, None
    p = RESULTS / f"qlearning_returns_seed{cfg.seed}.npy"
    if p.exists():
        return np.load(p), p
    return None, None


def reference_eval_for(cfg: TrainConfig):
    if not cfg.is_script_default():
        return None, None
    p = RESULTS / f"qlearning_eval_seed{cfg.seed}.csv"
    rows = read_csv_rows(p)
    return (rows[0], p) if rows else (None, None)


def edges_labels(edges):
    """Opisy przedziałów np.digitize: (-inf, e0), [e0, e1), ..., [en, inf)."""
    e = list(edges)
    out = []
    for i in range(len(e) + 1):
        lo = "−∞" if i == 0 else f"{e[i - 1]:g}"
        hi = "∞" if i == len(e) else f"{e[i]:g}"
        out.append(f"[{lo}; {hi})")
    return out
