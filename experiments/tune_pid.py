"""Dobór wzmocnień regulatora PID przeglądem siatki (uczciwy agent bazowy).

Strojenie odbywa się na innych epizodach (seed 0..49) niż ocena końcowa
(seed 1000+ w run_baselines.py), żeby nie dopasować PID do zbioru testowego.

Uruchomienie: python experiments/tune_pid.py
"""

import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from env import DroneAltitudeEnv  # noqa: E402
from agents.baselines import PIDAgent  # noqa: E402
from evaluate import run_episode, summarize  # noqa: E402

KP = [0.08, 0.12, 0.2, 0.3, 0.5]
KD = [0.1, 0.15, 0.25, 0.4]
KI = [0.0, 0.01, 0.05]
SEEDS = range(0, 50)

results = []
for kp, kd, ki in itertools.product(KP, KD, KI):
    episodes = [run_episode(DroneAltitudeEnv(), PIDAgent(kp=kp, ki=ki, kd=kd), s)[0] for s in SEEDS]
    s = summarize(episodes)
    results.append((s["mean_return"], s["success_rate"], s["mean_zone_fraction"], kp, ki, kd))

results.sort(reverse=True)
print("Najlepsze zestawy (sortowane po średnim zwrocie):")
for ret, succ, zone, kp, ki, kd in results[:5]:
    print(f"kp={kp:.2f} ki={ki:.2f} kd={kd:.2f} | zwrot {ret:7.1f} | sukces {succ:4.0%} | w strefie {zone:4.0%}")
