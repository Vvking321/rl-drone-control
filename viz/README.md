# Wizualizacja (viz/)

Aplikacja okienkowa do oglądania uczenia, oceny i zachowania agentów.
Nie ma własnej fizyki ani własnego algorytmu: importuje bez zmian `src/env.py`,
`src/agents/*` i `src/evaluate.py` i odtwarza krok po kroku te same pętle co
`experiments/train_qlearning.py` i `experiments/run_baselines.py`.

## Uruchomienie

```
.venv\Scripts\activate
pip install -r requirements-viz.txt
python viz/app.py
```

Sprawdzenie zgodności z kodem projektu (bez okna):

```
python viz/sprawdz_zgodnosc.py            # ok. 20 s
python viz/sprawdz_zgodnosc.py --pelny    # + pełne uczenie 10 000 epizodów (kilka minut)
```

## Zakładki

| Zakładka | Co robi | Zgodność z projektem |
|---|---|---|
| **Trening** | Uczenie Q-learning na żywo: dron, krzywa uczenia z ε, bieżący epizod (z, v, u), wartości Q w stanie, składniki nagrody. Tempo od 0,25× do MAX, praca krokowa, „Przewiń do epizodu”. Po uczeniu ocena na epizodach 1000+ i zapis do `results/viz/`. | 1:1 — każdy epizod jest porównywany ze wzorcem (`results/qlearning_returns_seed*.npy` albo wczytany przebieg), a ocena z plikiem CSV. |
| **Ocena i porównanie** | Q-learning, PID, progowy i losowy na tych samych epizodach; tabela metryk i odtwarzacz dowolnego epizodu (wszystkie drony obok siebie). | 1:1 z `results/baselines.csv` i `results/qlearning_eval_seed*.csv` (kolumna „Zgodność”). |
| **Tablica Q** | Akcja zachłanna i max Q w siatce (e × v) dla wybranego ciągu u; także na żywo w trakcie uczenia. | Odczyt tablicy, bez obliczeń. |
| **Piaskownica** | Swobodny lot: wiatr zmieniany w locie, ręczne podmuchy, sterowanie strzałkami ↑/↓. | **Poza protokołem eksperymentów** — tylko do zabawy i intuicji. |

## Parametry, które można zmieniać

Wszystkie parametry `train_qlearning.py` (epizody, α, γ, ε, ziarno, epizody oceny) oraz
siła wiatru `wind_std` (E5) i waga energii `alpha_u` (E6). Zmiana tych dwóch to zwykłe
parametry środowiska, więc wynik nadal jest wynikiem projektu — po prostu innego
eksperymentu (bez wzorca do porównania, dopóki go nie zapiszesz).

## Odtwarzanie eksperymentów

* `📂 Wczytaj…` — plik `results/qtable_seed*.npy` (wyniki skryptu) albo katalog z `results/viz/`.
* W zakładce Trening przycisk **Z wczytanego** ustawia parametry tego przebiegu; po Starcie
  uczenie jest powtarzane i porównywane epizod po epizodzie.
* Uczenie jest deterministyczne, więc „Przewiń do epizodu 4500” pokazuje dokładnie ten
  epizod, który był 4500. w oryginalnym uczeniu.

Zapis przebiegu (`results/viz/run_<data>_seed<N>/`): `config.json`, `qtable.npy`,
`returns.npy`, `eval.csv`. Pliki wyników skryptów nie są nadpisywane.
