"""Sprawdza, że wizualizacja daje wyniki identyczne z kodem projektu.

Uruchomienie (z katalogu głównego repozytorium):
    python viz/sprawdz_zgodnosc.py            # szybki test (ok. 20 s)
    python viz/sprawdz_zgodnosc.py --pelny    # dodatkowo pełne uczenie 10 000 epizodów (kilka minut)

Testy:
 1. Trainer z viz/ vs funkcja train() z experiments/train_qlearning.py:
    identyczne zwroty z każdego epizodu i identyczna tablica Q.
 2. Nagrywany epizod vs evaluate.run_episode: identyczne metryki.
 3. Składniki nagrody rysowane w aplikacji sumują się do nagrody z env.step.
 4. Ocena agentów bazowych vs results/baselines.csv.
 5. Ocena tablicy Q z results/qtable_seed0.npy vs results/qlearning_eval_seed0.csv.
 6. (--pelny) pełne uczenie vs results/qlearning_returns_seed0.npy i qlearning_eval_seed0.csv.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import core  # noqa: E402

sys.path.insert(0, str(core.ROOT / "experiments"))
from train_qlearning import train  # noqa: E402
from evaluate import run_episode  # noqa: E402
from agents.qlearning import QLearningAgent  # noqa: E402

results = []


def check(name, ok, details=""):
    results.append(ok)
    print(f"[{'OK  ' if ok else 'BŁĄD'}] {name} {details}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epizody", type=int, default=300, help="liczba epizodów w teście 1")
    p.add_argument("--pelny", action="store_true", help="pełne uczenie 10 000 epizodów (test 6)")
    args = p.parse_args()

    # 1. Trainer vs train()
    n = args.epizody
    cfg = core.TrainConfig(episodes=n)
    tr = core.Trainer(cfg)
    while not tr.finished:
        tr.step()
    ref_agent = QLearningAgent(alpha=cfg.alpha, gamma=cfg.gamma, seed=cfg.seed)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        ref_returns = train(ref_agent, n, 1.0, cfg.eps_end, cfg.eps_decay_frac,
                            seed=core.train_seed_base(cfg.seed))
    check(f"uczenie: zwroty {n} epizodów identyczne z train()", tr.returns == ref_returns)
    check("uczenie: tablica Q identyczna z train()", np.array_equal(tr.agent.q, ref_agent.q))
    check("uczenie: stan generatora agenta identyczny",
          tr.agent.rng.bit_generator.state == ref_agent.rng.bit_generator.state)

    # 2. i 3. Nagrywany epizod vs evaluate.run_episode, składniki nagrody
    ok_m, ok_r = True, True
    for make in (lambda: core.PIDAgent(), lambda: core.ThresholdAgent(), lambda: core.RandomAgent(seed=5)):
        for s in range(1000, 1010):
            m_ref, _ = run_episode(core.make_env(), make(), s)
            t = core.run_recorded_episode(core.make_env(), make(), s)
            ok_m &= m_ref == t.metrics
            a = t.arrays()
            comp = a["r_error"][1:] + a["r_energy"][1:] + a["r_goal"][1:] + a["r_fail"][1:]
            ok_r &= bool(np.allclose(comp, a["reward"][1:], rtol=0, atol=1e-12))
    check("nagrywany epizod: metryki identyczne z evaluate.run_episode", ok_m)
    check("składniki nagrody sumują się do nagrody z env.step", ok_r)

    # 4. Agenci bazowi vs baselines.csv
    for agent in core.baseline_agents():
        traces = list(core.evaluate_iter(agent, 100))
        s = core.summarize_traces(traces)
        ref = core.baseline_reference(agent.name)
        if ref is None:
            check(f"ocena {agent.name} vs baselines.csv", False, "(brak wiersza w CSV)")
            continue
        ok, diffs = core.compare_summary(s, ref)
        ok &= s["end_reasons"] == ref.get("end_reasons", s["end_reasons"])
        check(f"ocena '{agent.name}' identyczna z results/baselines.csv", ok, "; ".join(diffs))

    # 5. Tablica Q z pliku vs CSV
    qpath = core.RESULTS / "qtable_seed0.npy"
    if qpath.exists():
        src = core.load_q_source(qpath)
        s = core.summarize_traces(list(core.evaluate_iter(src.make_agent(), 100)))
        rows = core.read_csv_rows(src.eval_csv) if src.eval_csv else []
        if rows:
            ok, diffs = core.compare_summary(s, rows[0])
            check("ocena results/qtable_seed0.npy identyczna z qlearning_eval_seed0.csv", ok, "; ".join(diffs))

    # 6. Pełne uczenie
    if args.pelny:
        cfg = core.TrainConfig()
        tr = core.Trainer(cfg)
        while not tr.finished:
            tr.run_for(5.0)
            print(f"   ... epizod {tr.ep}/{cfg.episodes}", flush=True)
        ref, path = core.reference_returns_for(cfg)
        if ref is not None:
            same = len(ref) == len(tr.returns) and np.allclose(ref, tr.returns, rtol=0, atol=1e-9)
            check("pełne uczenie: zwroty identyczne z qlearning_returns_seed0.npy", same)
        ev_row, _ = core.reference_eval_for(cfg)
        s = core.summarize_traces(list(core.evaluate_iter(tr.eval_agent(), cfg.eval_episodes)))
        if ev_row:
            ok, diffs = core.compare_summary(s, ev_row)
            check("pełne uczenie: ocena identyczna z qlearning_eval_seed0.csv", ok, "; ".join(diffs))

    print(f"\nWynik: {sum(results)}/{len(results)} testów zaliczonych.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
