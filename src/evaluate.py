"""Wspólne funkcje do uruchamiania epizodów i liczenia metryk."""

import numpy as np

SUCCESS_ZONE_FRACTION = 0.8  # epizod udany: bez porażki i >= 80% kroków w strefie


def run_episode(env, agent, seed):
    """Przeprowadza jeden epizod i zwraca metryki oraz przebieg (do wykresów)."""
    obs, info = env.reset(seed=seed)
    agent.reset()
    total_reward, steps, in_zone = 0.0, 0, 0
    trace = {"t": [0.0], "z": [info["z"]], "u": [float(obs[3])], "b": [float(obs[2])]}
    while True:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        total_reward += reward
        steps += 1
        in_zone += int(info["in_zone"])
        trace["t"].append(steps * env.dt)
        trace["z"].append(info["z"])
        trace["u"].append(float(obs[3]))
        trace["b"].append(float(obs[2]))
        if terminated or truncated:
            break
    zone_fraction = in_zone / steps
    metrics = {
        "return": total_reward,
        "steps": steps,
        "failure": bool(terminated),
        "reason": info["reason"],
        "zone_fraction": zone_fraction,
        "energy_used": 1.0 - float(obs[2]),
        "success": (not terminated) and zone_fraction >= SUCCESS_ZONE_FRACTION,
    }
    return metrics, trace


def summarize(episodes):
    """Agreguje metryki z wielu epizodów."""
    returns = np.array([m["return"] for m in episodes])
    return {
        "episodes": len(episodes),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "success_rate": float(np.mean([m["success"] for m in episodes])),
        "failure_rate": float(np.mean([m["failure"] for m in episodes])),
        "mean_steps": float(np.mean([m["steps"] for m in episodes])),
        "mean_zone_fraction": float(np.mean([m["zone_fraction"] for m in episodes])),
        "mean_energy_used": float(np.mean([m["energy_used"] for m in episodes])),
    }
