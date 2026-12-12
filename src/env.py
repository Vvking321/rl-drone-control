"""Symulacja drona: sterowanie wysokością w jednym wymiarze (pion).

Środowisko jest zgodne z interfejsem Gymnasium (reset/step).
Opis formalny problemu: raport, rozdział 3 (Formalizacja problemu RL/MDP).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class DroneAltitudeEnv(gym.Env):
    """Dron jako punkt materialny poruszający się tylko w pionie.

    Obserwacja (4 liczby): [e, v, b, u]
        e - błąd wysokości, e = z - z_ref [m]
        v - prędkość pionowa [m/s], dodatnia = ruch w górę
        b - poziom baterii, od 0 (pusta) do 1 (pełna)
        u - znormalizowany ciąg silników, od 0 do 1
    Akcje (3): 0 - zmniejsz ciąg, 1 - utrzymaj ciąg, 2 - zwiększ ciąg.
    Wiatr nie jest częścią obserwacji (agent go nie widzi).
    """

    metadata = {"render_modes": []}

    def __init__(self, wind_std=0.5, max_steps=400):
        super().__init__()

        # --- Fizyka drona ---
        self.m = 1.0                        # masa [kg]
        self.g = 9.81                       # przyspieszenie ziemskie [m/s^2]
        self.t_max = 2.0 * self.m * self.g  # maksymalny ciąg [N]; zawis przy u = 0.5
        self.dt = 0.05                      # krok czasowy [s]
        self.delta_u = 0.05                 # zmiana ciągu po jednej akcji
        self.wind_std = wind_std            # siła podmuchów (odch. standardowe) [m/s^2]
        self.kappa = 0.05                   # zużycie baterii na jednostkę ciągu [1/s]

        # --- Zadanie ---
        self.z_ref = 5.0                    # wysokość docelowa [m]
        self.z0_range = (2.0, 8.0)          # przedział losowej wysokości startowej [m]
        self.u0 = 0.5                       # ciąg na starcie (zawis)
        self.e_max = 5.0                    # maksymalny dopuszczalny błąd wysokości [m]
        self.max_steps = max_steps          # limit kroków (400 kroków = 20 s)

        # --- Parametry nagrody (raport, rozdział 3) ---
        self.alpha_e = 1.0                  # waga kary za błąd wysokości
        self.alpha_u = 0.1                  # waga kary za zużycie energii
        self.r_goal = 1.0                   # bonus za utrzymanie wysokości
        self.r_fail = 100.0                 # kara za porażkę
        self.eps_e = 0.1                    # szerokość strefy docelowej [m]
        self.eps_v = 0.2                    # maks. prędkość w strefie docelowej [m/s]

        # --- Przestrzenie akcji i obserwacji (wymagane przez Gymnasium) ---
        self.action_space = spaces.Discrete(3)
        # Granice z zapasem: epizod kończy się, zanim |e| lub |v| je przekroczą.
        low = np.array([-2 * self.e_max, -20.0, 0.0, 0.0], dtype=np.float32)
        high = np.array([2 * self.e_max, 20.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def reset(self, seed=None, options=None):
        """Rozpoczyna nowy epizod i zwraca (obserwacja, info)."""
        super().reset(seed=seed)  # ustawia generator self.np_random (powtarzalność)
        self.z = float(self.np_random.uniform(*self.z0_range))
        self.v = 0.0
        self.u = self.u0
        self.b = 1.0
        self.steps = 0
        return self._obs(), self._info(reason=None, wind=0.0)

    def step(self, action):
        """Wykonuje jeden krok symulacji.

        Zwraca (obserwacja, nagroda, terminated, truncated, info):
        terminated = porażka, truncated = osiągnięty limit kroków.
        """
        if not self.action_space.contains(action):
            raise ValueError(f"Niedozwolona akcja: {action}")

        # 1. Zmiana ciągu zgodnie z akcją, obcięta do przedziału [0, 1]
        self.u = float(np.clip(self.u + self.delta_u * (int(action) - 1), 0.0, 1.0))

        # 2. Losowy podmuch wiatru (zakłócenie przyspieszenia)
        wind = float(self.np_random.normal(0.0, self.wind_std)) if self.wind_std > 0 else 0.0

        # 3. Nowa prędkość i wysokość: przyspieszenie = ciąg/masa - g + wiatr
        acc = self.u * self.t_max / self.m - self.g + wind
        self.v += acc * self.dt
        self.z += self.v * self.dt

        # 4. Zużycie baterii proporcjonalne do ciągu
        self.b = max(0.0, self.b - self.kappa * self.u * self.dt)
        self.steps += 1

        # 5. Warunki zakończenia epizodu
        e = self.z - self.z_ref
        reason = None
        if self.z <= 0.0:
            reason = "rozbicie"
        elif abs(e) > self.e_max:
            reason = "poza_zakresem"
        elif self.b <= 0.0:
            reason = "bateria"
        terminated = reason is not None
        truncated = (not terminated) and self.steps >= self.max_steps
        if truncated:
            reason = "limit_krokow"

        # 6. Nagroda: suma czterech składników (raport, rozdział 3)
        in_goal = abs(e) <= self.eps_e and abs(self.v) <= self.eps_v
        r_error = -self.alpha_e * abs(e) / self.e_max
        r_energy = -self.alpha_u * self.u
        r_goal = self.r_goal if in_goal else 0.0
        r_fail = -self.r_fail if terminated else 0.0
        reward = r_error + r_energy + r_goal + r_fail

        return self._obs(), reward, terminated, truncated, self._info(reason, wind)

    def _obs(self):
        """Obserwacja agenta: [e, v, b, u] (bez wiatru)."""
        return np.array([self.z - self.z_ref, self.v, self.b, self.u], dtype=np.float32)

    def _info(self, reason, wind):
        """Dodatkowe informacje do analizy (nie są widoczne dla agenta)."""
        e = self.z - self.z_ref
        return {
            "z": self.z,
            "wind": wind,
            "steps": self.steps,
            "in_zone": abs(e) <= self.eps_e,  # strefa docelowa do metryki sukcesu
            "reason": reason,                 # powód zakończenia epizodu (lub None)
        }
