"""Eksperymenty E1-E5 z rozdziału 5 raportu, uruchamiane jednym poleceniem.

Uruchomienie (z katalogu głównego repozytorium):
    python experiments/run_experiments.py            # wszystko (ok. 1-2 godzin, zależnie od procesora)
    python experiments/run_experiments.py --szybki   # próba na małej liczbie epizodów (ok. minuty)

Skrypt można przerwać (Ctrl+C) i uruchomić ponownie: ukończone uczenia są
wczytywane z dysku, a liczone są tylko brakujące.

E1  porównanie agentów (losowy, progowy, PID, Q-learning bazowy i wybrany)
E2  liczba epizodów uczenia
E3  rozdzielczość dyskretyzacji błędu wysokości i prędkości
E4  parametry uczenia alpha i gamma
E5  siła wiatru (uczenie i ocena przy tym samym wietrze)

Podział ziaren losowych (zbiory rozłączne):
    10000 + 100000 * ziarno ...  uczenie
    2000-2099                    walidacja: wybór najlepszego wariantu
    1000-1099                    test: wyniki podawane w raporcie
"""

import argparse
import copy
import csv
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from env import DroneAltitudeEnv  # noqa: E402
from agents.baselines import PIDAgent, RandomAgent, ThresholdAgent  # noqa: E402
from agents.qlearning import E_EDGES, V_EDGES, QLearningAgent  # noqa: E402
from evaluate import run_episode, summarize  # noqa: E402
from train_qlearning import train  # noqa: E402

TEST_START, VALID_START = 1000, 2000
CHECKPOINTS = (0.80, 0.85, 0.90, 0.95, 1.00)  # momenty kontrolne (część uczenia)
CURVE_POINTS = 100                            # liczba punktów krzywej uczenia

# Granice przedziałów błędu wysokości e i prędkości v (E3)
GRIDS = {
    "zgrubna": ([-3.0, -0.75, -0.1, 0.1, 0.75, 3.0],
                [-1.0, -0.2, 0.2, 1.0]),
    "bazowa": (E_EDGES, V_EDGES),
    # jak bazowa, ale strefa docelowa (|e| <= 0.1, |v| <= 0.2) jest podzielona na 3 części
    "gęsta": ([-3.0, -1.5, -0.75, -0.3, -0.1, -0.03, 0.03, 0.1, 0.3, 0.75, 1.5, 3.0],
              [-2.0, -1.0, -0.5, -0.2, -0.07, 0.07, 0.2, 0.5, 1.0, 2.0]),
}

BASE = {"episodes": 10000, "alpha": 0.1, "gamma": 0.99, "grid": "bazowa", "wind": 0.5}

# Każdy wariant zmienia jeden czynnik względem bazowego. W E5 wiatr jest badany
# dla dwóch dyskretyzacji, żeby sprawdzić, czy wniosek z E3 zależy od zakłóceń.
VARIANTS = {
    "bazowy": {},
    "epizody_3000": {"episodes": 3000},
    "epizody_20000": {"episodes": 20000},
    "siatka_zgrubna": {"grid": "zgrubna"},
    "siatka_gesta": {"grid": "gęsta"},
    "alfa_0.05": {"alpha": 0.05},
    "alfa_0.3": {"alpha": 0.3},
    "gamma_0.95": {"gamma": 0.95},
    "wiatr_0": {"wind": 0.0},
    "wiatr_1": {"wind": 1.0},
    "siatka_gesta_wiatr_0": {"grid": "gęsta", "wind": 0.0},
    "siatka_gesta_wiatr_1": {"grid": "gęsta", "wind": 1.0},
}

METRICS = ["mean_return", "success_rate", "failure_rate", "mean_zone_fraction",
           "mean_energy_used", "mean_steps"]


# --------------------------------------------------------------------------
# Uczenie i ocena jednego wariantu
# --------------------------------------------------------------------------

def evaluate(agent, wind, first_seed, n):
    env = DroneAltitudeEnv(wind_std=wind)
    episodes = [run_episode(env, agent, s)[0] for s in range(first_seed, first_seed + n)]
    summary = summarize(episodes)
    reasons = [m["reason"] for m in episodes]
    summary["end_reasons"] = {r: reasons.count(r) for r in sorted(set(reasons))}
    return summary


def greedy_copy(agent):
    """Kopia agenta bez eksploracji. Ocena na kopii nie wpływa na dalsze uczenie."""
    clone = copy.deepcopy(agent)
    clone.training = False
    return clone


def run_job(job):
    """Uczy jeden wariant z jednym ziarnem i zapisuje wynik do pliku JSON."""
    name, seed, cfg, n_eval, path = job
    start = time.time()
    e_edges, v_edges = GRIDS[cfg["grid"]]
    agent = QLearningAgent(alpha=cfg["alpha"], gamma=cfg["gamma"], seed=seed,
                           e_edges=e_edges, v_edges=v_edges)
    marks = {max(1, round(cfg["episodes"] * c)) for c in CHECKPOINTS}
    checkpoints = []

    def on_episode(ep):
        if ep in marks:
            s = evaluate(greedy_copy(agent), cfg["wind"], VALID_START, n_eval)
            checkpoints.append({"episode": ep, **{m: s[m] for m in METRICS}})

    returns = train(agent, cfg["episodes"], 1.0, 0.05, 0.7, seed=10_000 + seed * 100_000,
                    env=DroneAltitudeEnv(wind_std=cfg["wind"]),
                    on_episode=on_episode, verbose=False)
    train_time = time.time() - start
    chunks = np.array_split(np.array(returns), min(CURVE_POINTS, len(returns)))
    result = {
        "variant": name, "seed": seed, "config": cfg, "n_eval": n_eval,
        "states": int(np.prod(agent.q.shape[:-1])),
        "test": evaluate(greedy_copy(agent), cfg["wind"], TEST_START, n_eval),
        "validation": checkpoints[-1],
        "checkpoints": checkpoints,
        "curve_episode": np.cumsum([len(c) for c in chunks]).tolist(),
        "curve_return": [float(c.mean()) for c in chunks],
        "time_s": round(train_time, 1),
    }
    np.save(path.replace(".json", ".npy"), agent.q)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)  # plik pojawia się dopiero, gdy jest kompletny
    return result


def load_result(path, cfg, n_eval):
    """Wczytuje gotowy wynik, o ile policzono go z tymi samymi ustawieniami."""
    try:
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
    except (OSError, ValueError):
        return None
    return r if r["config"] == cfg and r["n_eval"] == n_eval else None


# --------------------------------------------------------------------------
# Tabele
# --------------------------------------------------------------------------

def aggregate(runs):
    """Średnia i odchylenie standardowe po ziarnach."""
    row = {"seeds": len(runs), "states": runs[0]["states"],
           "time_s": float(np.mean([r["time_s"] for r in runs])),
           "validation_return": float(np.mean([r["validation"]["mean_return"] for r in runs])),
           "min_checkpoint_success": float(np.mean(
               [min(c["success_rate"] for c in r["checkpoints"]) for r in runs]))}
    for m in METRICS:
        values = [r["test"][m] for r in runs]
        row[m], row[m + "_std"] = float(np.mean(values)), float(np.std(values))
    return row


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# Wykresy
# --------------------------------------------------------------------------

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
PID_COLOR = "#666666"


def variant_colors(names):
    """Wariant bazowy jest na każdym wykresie niebieski, siatka gęsta zielona."""
    fixed = {"bazowy": COLORS[0], "siatka_gesta": COLORS[2]}
    free = [c for c in COLORS if c not in [fixed[n] for n in names if n in fixed]]
    return [fixed[n] if n in fixed else free.pop(0) for n in names]


def style(ax, xlabel, ylabel, grid_axis="y"):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def dots(ax, x, values, color, fmt, label=None):
    """Wynik każdego ziarna jako punkt i średnia jako kreska z podpisem."""
    offsets = np.linspace(-0.14, 0.14, len(values)) if len(values) > 1 else [0]
    ax.scatter(x + np.array(offsets), values, s=42, color=color, edgecolor="white",
               linewidth=1.2, zorder=3, label=label)
    mean = float(np.mean(values))
    ax.hlines(mean, x - 0.26, x + 0.26, color=INK, linewidth=2, zorder=2)
    ax.annotate(fmt.format(mean), (x + 0.28, mean), va="center", fontsize=9, color=INK)


def plot_experiment(path, title, items, runs, pid):
    """Lewy panel: krzywe uczenia. Prawy: skuteczność na zbiorze testowym."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1.25, 1])
    colors = variant_colors([name for name, _ in items])
    for i, (name, label) in enumerate(items):
        curves = np.array([r["curve_return"] for r in runs[name]])
        x = runs[name][0]["curve_episode"]
        ax1.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=colors[i], alpha=0.15, linewidth=0)
        ax1.plot(x, curves.mean(axis=0), color=colors[i], linewidth=2, label=label)
        dots(ax2, i, [100 * r["test"]["success_rate"] for r in runs[name]], colors[i], "{:.0f}%")
    ax1.axhline(pid["mean_return"], color=PID_COLOR, linestyle="--", linewidth=1.2, label="PID")
    style(ax1, "epizod uczenia", "średni zwrot w uczeniu")
    ax1.legend(frameon=False, fontsize=9)
    ax1.set_title("Uczenie (linia: średnia, pasmo: min-max po ziarnach)", fontsize=10, color=MUTED)
    ax2.set_xticks(range(len(items)), [label for _, label in items], fontsize=9)
    ax2.set_xlim(-0.5, len(items) - 0.3)
    ax2.set_ylim(-5, 108)
    style(ax2, "", "skuteczność [%]")
    ax2.set_title("Test (punkt: jedno ziarno, kreska: średnia)", fontsize=10, color=MUTED)
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_wind(path, series, winds):
    """E5: skuteczność i zwrot w zależności od siły wiatru."""
    colors = [COLORS[0], COLORS[2], PID_COLOR]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, scale, ylabel in ((axes[0], "success_rate", 100, "skuteczność [%]"),
                                   (axes[1], "mean_return", 1, "średni zwrot")):
        for i, (label, data) in enumerate(series):
            shift = (i - 1) * 0.02  # rozsunięcie, żeby punkty się nie zasłaniały
            means = [scale * np.mean([s[key] for s in data[w]]) for w in winds]
            ax.plot(np.array(winds) + shift, means, color=colors[i], linewidth=2,
                    marker="D", markersize=8, markeredgecolor="white", label=label)
            for w in winds:
                ax.scatter([w + shift] * len(data[w]), [scale * s[key] for s in data[w]],
                           s=20, color=colors[i], alpha=0.5, linewidth=0, zorder=2)
        ax.set_xticks(winds)
        style(ax, "odchylenie standardowe wiatru [m/s²]", ylabel)
    axes[0].set_ylim(-5, 108)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("E5: wpływ siły wiatru (romb: średnia, małe punkty: ziarna)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_stability(path, items, runs):
    """Skuteczność w kolejnych momentach kontrolnych, osobny panel dla każdej siatki."""
    fig, axes = plt.subplots(1, len(items), figsize=(11, 3.8), sharey=True)
    colors = variant_colors([name for name, _ in items])
    for i, (ax, (name, label)) in enumerate(zip(axes, items)):
        for r in runs[name]:
            ax.plot([c["episode"] for c in r["checkpoints"]],
                    [100 * c["success_rate"] for c in r["checkpoints"]],
                    color=colors[i], linewidth=1.6, marker="o", markersize=5, alpha=0.75)
        ax.set_title(label.replace("\n", " "), fontsize=10, color=INK)
        style(ax, "epizod uczenia", "skuteczność [%]" if i == 0 else "")
    axes[0].set_ylim(-5, 108)
    fig.suptitle("Stabilność strategii w końcówce uczenia (linia: jedno ziarno, zbiór walidacyjny)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Program główny
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Eksperymenty E1-E5")
    parser.add_argument("--ziarna", type=int, default=5, help="liczba ziaren na wariant")
    parser.add_argument("--procesy", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="liczba uczeń liczonych równolegle")
    parser.add_argument("--szybki", action="store_true",
                        help="próba: 50 razy mniej epizodów, 2 ziarna, osobny katalog")
    parser.add_argument("--out", default=None, help="katalog wyników")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # stare konsole Windows

    n_eval, shrink, seeds, folder = 100, 1, args.ziarna, "eksperymenty"
    if args.szybki:
        n_eval, shrink, seeds, folder = 10, 50, 2, "eksperymenty_proba"
    out = args.out or os.path.join(HERE, "..", "results", folder)
    runs_dir = os.path.join(out, "przebiegi")
    os.makedirs(runs_dir, exist_ok=True)

    # 1. Lista uczeń: gotowe wczytujemy, brakujące liczymy (najdłuższe najpierw)
    runs, jobs = {name: {} for name in VARIANTS}, []
    for name, change in VARIANTS.items():
        cfg = {**BASE, **change}
        cfg["episodes"] //= shrink
        for seed in range(seeds):
            path = os.path.join(runs_dir, f"{name}_seed{seed}.json")
            done = load_result(path, cfg, n_eval)
            if done:
                runs[name][seed] = done
            else:
                jobs.append((name, seed, cfg, n_eval, path))
    jobs.sort(key=lambda j: -j[2]["episodes"])
    total = sum(j[2]["episodes"] for j in jobs)
    print(f"Uczenia gotowe: {len(VARIANTS) * seeds - len(jobs)}, do policzenia: {len(jobs)}, "
          f"procesy: {args.procesy}", flush=True)

    start, finished = time.time(), 0
    if jobs:
        with mp.Pool(min(args.procesy, len(jobs))) as pool:
            for i, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
                runs[r["variant"]][r["seed"]] = r
                finished += r["config"]["episodes"]
                left = (time.time() - start) * (total - finished) / finished / 60
                print(f"[{i:2d}/{len(jobs)}] {r['variant']:22s} ziarno {r['seed']} | "
                      f"zwrot {r['test']['mean_return']:7.1f} | sukces {r['test']['success_rate']:4.0%} | "
                      f"zostało ok. {left:.0f} min", flush=True)
    runs = {name: [by_seed[s] for s in sorted(by_seed)] for name, by_seed in runs.items()}

    # 2. Agenci bazowi na tych samych epizodach testowych
    baselines = {a.name: evaluate(a, BASE["wind"], TEST_START, n_eval)
                 for a in (RandomAgent(seed=0), ThresholdAgent(), PIDAgent())}
    winds = [0.0, 0.5, 1.0]
    pid_wind = {w: [evaluate(PIDAgent(), w, TEST_START, n_eval)] for w in winds}

    # 3. Tabele
    write_csv(os.path.join(out, "wyniki_wszystkie.csv"), [
        {"variant": name, "seed": r["seed"], **r["config"], "states": r["states"],
         "validation_return": r["validation"]["mean_return"],
         **{m: r["test"][m] for m in ["mean_return", "std_return", *METRICS[1:]]},
         "end_reasons": "; ".join(f"{k}: {v}" for k, v in r["test"]["end_reasons"].items()),
         "time_s": r["time_s"]}
        for name in VARIANTS for r in runs[name]])
    table = {name: aggregate(runs[name]) for name in VARIANTS}
    write_csv(os.path.join(out, "podsumowanie.csv"),
              [{"variant": n, **runs[n][0]["config"], **row} for n, row in table.items()])

    # 4. Wybór wariantu na zbiorze walidacyjnym (tylko przy standardowym wietrze)
    candidates = [n for n in VARIANTS if runs[n][0]["config"]["wind"] == BASE["wind"]]
    best = max(candidates, key=lambda n: table[n]["validation_return"])
    rows = [{"agent": n, **{m: s[m] for m in METRICS}} for n, s in baselines.items()]
    for label, name in dict([("Q-learning bazowy", "bazowy"),
                             (f"Q-learning wybrany ({best})", best)]).items():
        rows.append({"agent": label, **{m: table[name][m] for m in METRICS}})
    write_csv(os.path.join(out, "E1_porownanie.csv"), rows)

    # 5. Wykresy
    pid = baselines["PID"]
    eps = {n: f"{runs[n][0]['config']['episodes']}" for n in VARIANTS}
    plot_experiment(os.path.join(out, "E2_epizody.png"), "E2: liczba epizodów uczenia",
                    [(n, eps[n]) for n in ("epizody_3000", "bazowy", "epizody_20000")], runs, pid)
    grids = [(n, f"{g}\n({table[n]['states']} stanów)") for n, g in
             (("siatka_zgrubna", "zgrubna"), ("bazowy", "bazowa"), ("siatka_gesta", "gęsta"))]
    plot_experiment(os.path.join(out, "E3_dyskretyzacja.png"), "E3: rozdzielczość dyskretyzacji", grids, runs, pid)
    plot_experiment(os.path.join(out, "E4_parametry.png"), "E4: parametry uczenia",
                    [("bazowy", "bazowy\nα=0,1 γ=0,99"), ("alfa_0.05", "α=0,05"),
                     ("alfa_0.3", "α=0,3"), ("gamma_0.95", "γ=0,95")], runs, pid)
    by_wind = [("Q-learning, siatka bazowa", ("wiatr_0", "bazowy", "wiatr_1")),
               ("Q-learning, siatka gęsta", ("siatka_gesta_wiatr_0", "siatka_gesta", "siatka_gesta_wiatr_1"))]
    series = [(label, {w: [r["test"] for r in runs[n]] for w, n in zip(winds, names)})
              for label, names in by_wind]
    plot_wind(os.path.join(out, "E5_wiatr.png"), [*series, ("PID", pid_wind)], winds)
    plot_stability(os.path.join(out, "stabilnosc.png"), grids, runs)

    # 6. Podsumowanie w konsoli
    print(f"\n{'agent':44s} {'zwrot':>8s} {'sukces':>7s} {'porażki':>8s} {'w strefie':>10s}")
    for r in rows:
        print(f"{r['agent']:44s} {r['mean_return']:8.1f} {r['success_rate']:7.0%} "
              f"{r['failure_rate']:8.0%} {r['mean_zone_fraction']:10.0%}")
    print(f"\n{'wariant':24s} {'zwrot':>15s} {'sukces':>13s}")
    for n, t in table.items():
        print(f"{n:24s} {t['mean_return']:7.1f} ± {t['mean_return_std']:5.1f} "
              f"{t['success_rate']:6.0%} ± {t['success_rate_std']:4.0%}")
    for w in winds:
        print(f"PID przy wietrze {w}: zwrot {pid_wind[w][0]['mean_return']:.1f}, "
              f"sukces {pid_wind[w][0]['success_rate']:.0%}")
    print(f"\nWyniki zapisano w {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
