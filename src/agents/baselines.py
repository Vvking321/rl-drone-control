"""Agenci bazowi do porównania z agentem uczącym się.

Każdy agent ma ten sam interfejs:
    reset()      - przygotowanie do nowego epizodu,
    act(obs)     - wybór akcji (0, 1 lub 2) na podstawie obserwacji [e, v, b, u].

Akcja zmienia ciąg o stały krok, więc agenci 'progowy' i PID najpierw liczą
pożądany ciąg u_des, a potem wybierają akcję, która przybliża ciąg do u_des.
"""

import numpy as np

U_HOVER = 0.5   # ciąg potrzebny do zawisu (ciąg równoważy grawitację)
DELTA_U = 0.05  # zmiana ciągu po jednej akcji (jak w środowisku)


def action_towards(u, u_des, delta_u=DELTA_U):
    """Zwraca akcję, która przybliża aktualny ciąg u do pożądanego u_des."""
    if u_des > u + delta_u / 2:
        return 2  # zwiększ ciąg
    if u_des < u - delta_u / 2:
        return 0  # zmniejsz ciąg
    return 1      # utrzymaj ciąg


class RandomAgent:
    """Agent losowy: wybiera każdą akcję z równym prawdopodobieństwem."""

    name = "losowy"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs):
        return int(self.rng.integers(3))


class ThresholdAgent:
    """Prosta reguła progowa: za nisko -> więcej ciągu, za wysoko -> mniej.

    Nie uwzględnia prędkości, więc przy bezwładności drona może oscylować.
    """

    name = "progowy"

    def __init__(self, band=0.1, u_low=0.4, u_high=0.6):
        self.band = band        # szerokość strefy bez reakcji [m]
        self.u_low = u_low      # ciąg, gdy dron jest za wysoko
        self.u_high = u_high    # ciąg, gdy dron jest za nisko

    def reset(self):
        pass

    def act(self, obs):
        e, v, b, u = obs
        if e < -self.band:
            u_des = self.u_high
        elif e > self.band:
            u_des = self.u_low
        else:
            u_des = U_HOVER
        return action_towards(u, u_des)


class PIDAgent:
    """Regulator PID wysokości z przeliczeniem na akcje dyskretne.

    u_des = U_HOVER + kp * (-e) + ki * całka(-e) + kd * (-v)
    Człon różniczkujący używa prędkości v (pochodna błędu e to v),
    co eliminuje skoki przy zmianie wartości zadanej.
    """

    name = "PID"

    # Domyślne wzmocnienia dobrane w experiments/tune_pid.py (przegląd siatki).
    def __init__(self, kp=0.30, ki=0.0, kd=0.25, dt=0.05, i_limit=5.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt = dt
        self.i_limit = i_limit  # ograniczenie całki (zapobiega nasyceniu)
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def act(self, obs):
        e, v, b, u = obs
        self.integral = float(np.clip(self.integral + (-e) * self.dt,
                                      -self.i_limit, self.i_limit))
        u_des = U_HOVER + self.kp * (-e) + self.ki * self.integral + self.kd * (-v)
        u_des = float(np.clip(u_des, 0.0, 1.0))
        return action_towards(u, u_des)
