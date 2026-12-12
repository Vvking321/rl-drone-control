"""Agent Q-learning z tablicą wartości Q (wersja tablicowa).

Ciągła obserwacja [e, v, b, u] jest zamieniana na indeks komórki tablicy:
    e i v - przedziały (gęstsze blisko zera, gdzie potrzebna jest precyzja),
    u     - ciąg zmienia się co 0.05, więc ma dokładnie 21 poziomów,
    b     - bateria; domyślnie jeden przedział (pomijana), opcjonalnie więcej.
"""

import numpy as np

E_EDGES = [-3.0, -1.5, -0.75, -0.3, -0.1, 0.1, 0.3, 0.75, 1.5, 3.0]  # 11 przedziałów
V_EDGES = [-2.0, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 2.0]               # 9 przedziałów
U_LEVELS = 21                                                        # 0.00, 0.05, ..., 1.00
B_EDGES = []                                                         # 1 przedział


class QLearningAgent:
    name = "Q-learning"

    def __init__(self, alpha=0.1, gamma=0.99, epsilon=1.0, seed=None,
                 e_edges=E_EDGES, v_edges=V_EDGES, b_edges=B_EDGES):
        self.alpha = alpha        # współczynnik uczenia
        self.gamma = gamma        # współczynnik dyskontowania
        self.epsilon = epsilon    # prawdopodobieństwo akcji losowej (eksploracja)
        self.e_edges = np.array(e_edges)
        self.v_edges = np.array(v_edges)
        self.b_edges = np.array(b_edges)
        shape = (len(e_edges) + 1, len(v_edges) + 1, U_LEVELS, len(b_edges) + 1, 3)
        self.q = np.zeros(shape)  # tablica Q: stan (4 indeksy) x akcja
        self.rng = np.random.default_rng(seed)
        self.training = True      # False = tylko akcje zachłanne (ewaluacja)

    def discretize(self, obs):
        """Zamienia obserwację [e, v, b, u] na krotkę indeksów tablicy Q."""
        e, v, b, u = obs
        return (int(np.digitize(e, self.e_edges)),
                int(np.digitize(v, self.v_edges)),
                int(round(u / 0.05)),
                int(np.digitize(b, self.b_edges)))

    def reset(self):
        pass

    def act(self, obs):
        """Strategia epsilon-zachłanna (w trakcie uczenia) lub zachłanna (ewaluacja)."""
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(3))
        q_values = self.q[self.discretize(obs)]
        best = np.flatnonzero(q_values == q_values.max())  # remisy rozstrzygane losowo
        return int(self.rng.choice(best))

    def update(self, obs, action, reward, next_obs, terminated):
        """Reguła Q-learningu: Q(s,a) += alpha * (r + gamma * max Q(s') - Q(s,a)).

        Po porażce (terminated) nie ma stanu następnego, więc cel to samo r.
        Przy limicie kroków (truncated) stan następny istnieje, więc liczymy max Q(s').
        """
        s, s_next = self.discretize(obs), self.discretize(next_obs)
        target = reward if terminated else reward + self.gamma * self.q[s_next].max()
        self.q[s + (action,)] += self.alpha * (target - self.q[s + (action,)])
