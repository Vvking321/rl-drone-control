"""Testy środowiska DroneAltitudeEnv: przypadki brzegowe i powtarzalność.

Uruchomienie (z katalogu głównego repozytorium):
    python scripts/test_env.py
"""

import os
import sys

# Pozwala zaimportować src/env.py bez instalowania projektu jako pakietu.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from env import DroneAltitudeEnv  # noqa: E402


def run_episode(env, policy, seed=0):
    """Przeprowadza jeden epizod i zwraca podsumowanie."""
    obs, info = env.reset(seed=seed)
    total_reward, steps = 0.0, 0
    while True:
        obs, reward, terminated, truncated, info = env.step(policy(obs, env))
        total_reward += reward
        steps += 1
        if terminated or truncated:
            return {"steps": steps, "return": total_reward, "reason": info["reason"],
                    "z": info["z"], "obs": obs, "terminated": terminated}


def random_policy(obs, env):
    return int(env.np_random.integers(3))


results = []


def check(name, condition, details=""):
    results.append(condition)
    status = "OK  " if condition else "BŁĄD"
    print(f"[{status}] {name} {details}")


# 1. Agent losowy kończy kilka epizodów bez błędów programu
for seed in range(5):
    r = run_episode(DroneAltitudeEnv(), random_policy, seed=seed)
    check(f"agent losowy, seed={seed}", r["reason"] is not None,
          f"-> {r['steps']} kroków, zwrot {r['return']:.1f}, powód: {r['reason']}")

# 2. Ciągłe zmniejszanie ciągu kończy się rozbiciem
r = run_episode(DroneAltitudeEnv(), lambda o, e: 0)
check("tylko 'zmniejsz ciąg' -> rozbicie", r["reason"] == "rozbicie" and r["terminated"])

# 3. Ciągłe zwiększanie ciągu kończy się wylotem poza zakres
r = run_episode(DroneAltitudeEnv(), lambda o, e: 2)
check("tylko 'zwiększ ciąg' -> poza zakresem", r["reason"] == "poza_zakresem" and r["terminated"])

# 4. Bez wiatru 'utrzymaj ciąg' w zawisie trzyma drona w miejscu do limitu kroków
env = DroneAltitudeEnv(wind_std=0.0)
z0 = env.reset(seed=0)[1]["z"]
r = run_episode(env, lambda o, e: 1)
check("bez wiatru 'utrzymaj' -> zawis do limitu kroków",
      r["reason"] == "limit_krokow" and not r["terminated"] and abs(r["z"] - z0) < 1e-6,
      f"(z start {z0:.3f} m, z koniec {r['z']:.3f} m)")

# 5. Bateria: przy bardzo dużym zużyciu epizod kończy się z powodu baterii
env = DroneAltitudeEnv(wind_std=0.0)
env.kappa = 10.0
r = run_episode(env, lambda o, e: 1)
check("szybkie zużycie -> pusta bateria", r["reason"] == "bateria" and r["obs"][2] == 0.0)

# 6. Ciąg nigdy nie wychodzi poza przedział [0, 1]
env = DroneAltitudeEnv()
env.reset(seed=0)
thrusts = [env.step(2)[0][3] for _ in range(5)]
check("ciąg obcięty do [0, 1]", all(0.0 <= u <= 1.0 for u in thrusts))

# 7. Niedozwolona akcja zgłasza błąd
env = DroneAltitudeEnv()
env.reset(seed=0)
try:
    env.step(5)
    check("niedozwolona akcja -> błąd", False)
except ValueError:
    check("niedozwolona akcja -> błąd", True)

# 8. Powtarzalność: ten sam seed daje ten sam przebieg
a = run_episode(DroneAltitudeEnv(), random_policy, seed=3)
b = run_episode(DroneAltitudeEnv(), random_policy, seed=3)
check("powtarzalność dla tego samego seed", a["steps"] == b["steps"] and a["return"] == b["return"])

print(f"\nWynik: {sum(results)}/{len(results)} testów zaliczonych.")
sys.exit(0 if all(results) else 1)
