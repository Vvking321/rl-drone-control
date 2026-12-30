"""Uczenie agenta Q-learning i ocena na tych samych epizodach co agenci bazowi.

Uruchomienie (z katalogu głównego repozytorium):
    python experiments/train_qlearning.py
Wyniki w results/: krzywa uczenia, metryki ewaluacji, tablica Q.
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from env import DroneAltitudeEnv  # noqa: E402
from agents.qlearning import QLearningAgent  # noqa: E402
from evaluate import run_episode, summarize  # noqa: E402


def train(agent, episodes, eps_start, eps_end, eps_decay_frac, seed,
          env=None, on_episode=None, verbose=True):
    """Pętla uczenia. Epsilon maleje liniowo przez część epizodów, potem jest stały.

    env        - środowisko (domyślnie standardowe DroneAltitudeEnv),
    on_episode - funkcja wywoływana po każdym epizodzie z jego numerem (od 1),
    verbose    - czy wypisywać postęp.
    """
    env = DroneAltitudeEnv() if env is None else env
    returns = []
    decay_episodes = max(1, int(episodes * eps_decay_frac))
    for ep in range(episodes):
        agent.epsilon = max(eps_end, eps_start - (eps_start - eps_end) * ep / decay_episodes)
        obs, _ = env.reset(seed=seed + ep)
        total = 0.0
        while True:
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated)
            obs, total = next_obs, total + reward
            if terminated or truncated:
                break
        returns.append(total)
        if on_episode is not None:
            on_episode(ep + 1)
        if verbose and (ep + 1) % max(1, episodes // 10) == 0:
            print(f"epizod {ep + 1:5d}/{episodes} | epsilon {agent.epsilon:.2f} | "
                  f"średni zwrot (ost. 100) {np.mean(returns[-100:]):8.1f}")
    return returns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-frac", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    agent = QLearningAgent(alpha=args.alpha, gamma=args.gamma, seed=args.seed)
    start = time.time()
    # Epizody uczące mają ziarna od seed*100000, więc nie pokrywają się z ewaluacją (1000+).
    returns = train(agent, args.episodes, 1.0, args.eps_end, args.eps_decay_frac,
                    seed=10_000 + args.seed * 100_000)
    print(f"Czas uczenia: {time.time() - start:.0f} s")

    # Ewaluacja: akcje zachłanne, te same epizody (seed 1000+) co w run_baselines.py
    agent.training = False
    episodes = [run_episode(DroneAltitudeEnv(), agent, s)[0]
                for s in range(1000, 1000 + args.eval_episodes)]
    s = summarize(episodes)
    print(f"Ewaluacja: zwrot {s['mean_return']:.1f} ± {s['std_return']:.1f} | "
          f"sukces {s['success_rate']:.0%} | porażki {s['failure_rate']:.0%} | "
          f"w strefie {s['mean_zone_fraction']:.0%} | energia {s['mean_energy_used']:.2f}")

    tag = f"seed{args.seed}"
    with open(os.path.join(args.out, f"qlearning_eval_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["agent", "seed", *s.keys()])
        writer.writeheader()
        writer.writerow({"agent": agent.name, "seed": args.seed, **s})
    np.save(os.path.join(args.out, f"qtable_{tag}.npy"), agent.q)
    np.save(os.path.join(args.out, f"qlearning_returns_{tag}.npy"), np.array(returns))

    # Krzywa uczenia: zwrot w kolejnych epizodach i średnia krocząca
    window = 100
    moving = np.convolve(returns, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(returns, color="lightgray", linewidth=0.6, label="zwrot w epizodzie")
    ax.plot(range(window - 1, len(returns)), moving, label=f"średnia krocząca ({window})")
    ax.set_xlabel("epizod uczenia")
    ax.set_ylabel("zwrot")
    ax.set_title("Krzywa uczenia agenta Q-learning")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"qlearning_krzywa_{tag}.png"), dpi=150)
    print(f"Zapisano wyniki w {args.out}")


if __name__ == "__main__":
    main()
