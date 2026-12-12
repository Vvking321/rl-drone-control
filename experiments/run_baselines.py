"""Ocena agentów bazowych (losowy, progowy, PID) na tych samych epizodach.

Uruchomienie (z katalogu głównego repozytorium):
    python experiments/run_baselines.py
Wyniki: results/baselines.csv oraz wykres results/baselines_przebieg.png
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")  # zapis do pliku bez otwierania okna
import matplotlib.pyplot as plt  # noqa: E402

from env import DroneAltitudeEnv  # noqa: E402
from agents.baselines import RandomAgent, ThresholdAgent, PIDAgent  # noqa: E402
from evaluate import run_episode, summarize  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    agents = [RandomAgent(seed=0), ThresholdAgent(), PIDAgent()]
    seeds = range(1000, 1000 + args.episodes)  # te same epizody dla każdego agenta
    rows = []
    for agent in agents:
        env = DroneAltitudeEnv()
        episodes = [run_episode(env, agent, seed)[0] for seed in seeds]
        summary = summarize(episodes)
        reasons = {}
        for m in episodes:
            reasons[m["reason"]] = reasons.get(m["reason"], 0) + 1
        summary["agent"] = agent.name
        summary["end_reasons"] = "; ".join(f"{k}: {v}" for k, v in sorted(reasons.items()))
        rows.append(summary)
        print(f"{agent.name:8s} zwrot {summary['mean_return']:8.1f} ± {summary['std_return']:6.1f} | "
              f"sukces {summary['success_rate']:5.0%} | porażki {summary['failure_rate']:5.0%} | "
              f"w strefie {summary['mean_zone_fraction']:5.0%} | energia {summary['mean_energy_used']:.2f} | "
              f"kroki {summary['mean_steps']:5.1f} | {summary['end_reasons']}")

    csv_path = os.path.join(args.out, "baselines.csv")
    fields = ["agent", "episodes", "mean_return", "std_return", "success_rate", "failure_rate",
              "mean_zone_fraction", "mean_energy_used", "mean_steps", "end_reasons"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})

    # Wykres przykładowego epizodu dla każdego agenta (ten sam seed)
    fig, (ax_z, ax_u) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for agent in agents:
        _, trace = run_episode(DroneAltitudeEnv(), agent, seed=1000)
        ax_z.plot(trace["t"], trace["z"], label=agent.name)
        ax_u.plot(trace["t"], trace["u"], label=agent.name)
    ax_z.axhline(5.0, color="gray", linestyle="--", linewidth=1, label="cel (5 m)")
    ax_z.set_ylabel("wysokość z [m]")
    ax_z.legend(loc="best")
    ax_u.set_ylabel("ciąg u [-]")
    ax_u.set_xlabel("czas [s]")
    fig.suptitle("Przykładowy epizod agentów bazowych (seed 1000)")
    fig.tight_layout()
    png_path = os.path.join(args.out, "baselines_przebieg.png")
    fig.savefig(png_path, dpi=150)
    print(f"\nZapisano: {csv_path}\nZapisano: {png_path}")


if __name__ == "__main__":
    main()
