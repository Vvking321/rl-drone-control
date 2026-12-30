# rl-drone-control

Projekt z przedmiotu **Uczenie się ze wzmocnieniem** (Wydział Elektrotechniki i Informatyki, Politechnika Rzeszowska, rok akademicki 2026/2027).

## Opis projektu

Celem projektu jest samodzielne zaprojektowanie, zaimplementowanie i przeanalizowanie systemu wykorzystującego uczenie się ze wzmocnieniem do sterowania uproszczonym modelem drona w symulacji. Agent uczy się sterować ciągiem tak, aby osiągnąć i utrzymać zadaną wysokość przy ograniczeniach energii i zakłóceniach, a jego działanie jest porównywane z agentem bazowym.

## Uruchomienie

### 1. Przygotowanie środowiska (Python 3.12)

```
git clone https://github.com/Vvking321/rl-drone-control.git
cd rl-drone-control
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
```

### 2. Sprawdzenie środowiska

```
python scripts/check_env.py
```

### 3. Testy środowiska

```
python scripts/test_env.py
```

Sprawdza przypadki brzegowe symulacji (rozbicie, wylot poza zakres, pusta bateria, zawis bez wiatru, obcięcie ciągu, niedozwolona akcja, powtarzalność). Oczekiwany wynik: `12/12 testów zaliczonych`.

### 4. Eksperymenty

Wszystkie polecenia uruchamia się z katalogu głównego repozytorium. Wyniki trafiają do `results/`.

| Polecenie | Co robi | Wyniki |
|---|---|---|
| `python experiments/tune_pid.py` | dobór wzmocnień regulatora PID (przegląd 60 kombinacji, ziarna 0–49) | wypis w konsoli |
| `python experiments/run_baselines.py` | ocena agentów bazowych (losowy, progowy, PID) na 100 epizodach (ziarna 1000–1099) | `baselines.csv`, `baselines_przebieg.png` |
| `python experiments/train_qlearning.py` | uczenie agenta Q-learning (10 000 epizodów) i ocena na tych samych 100 epizodach | `qlearning_eval_seed0.csv`, `qlearning_krzywa_seed0.png`, `qtable_seed0.npy`, `qlearning_returns_seed0.npy` |
| `python experiments/run_experiments.py` | eksperymenty E1–E5: 12 wariantów × 5 ziaren (ok. 1–2 godzin, można przerwać i wznowić; próba: `--szybki`) | katalog `eksperymenty/`: tabele CSV, wykresy, przebiegi |

Uczenie z innym ziarnem lub liczbą epizodów, np.:

```
python experiments/train_qlearning.py --seed 1 --episodes 3000
```

Pozostałe parametry (`--alpha`, `--gamma`, `--eps-end`, `--eps-decay-frac`, `--eval-episodes`, `--out`) opisuje `python experiments/train_qlearning.py --help`. Wyniki są powtarzalne: te same ziarna dają te same liczby.

## Struktura repozytorium

```
src/env.py                     środowisko (symulacja drona, interfejs Gymnasium)
src/evaluate.py                uruchamianie epizodów i metryki
src/agents/baselines.py        agenci bazowi: losowy, progowy, PID
src/agents/qlearning.py        agent Q-learning (tablica Q)
experiments/                   skrypty eksperymentów
scripts/                       sprawdzenie środowiska i testy
results/                       wyniki, wykresy, tablice Q
report/                        sprawozdanie w LaTeX-u
docs/                          rejestr wsparcia AI, stan projektu
viz/                           aplikacja do wizualizacji (opis w viz/README.md)
```

## Sprawozdanie

Sprawozdanie znajduje się w katalogu `report/` (plik `raport.tex`). Kompilacja:

```
cd report
pdflatex raport.tex
pdflatex raport.tex
```

## Wsparcie AI

Korzystanie z narzędzi AI jest dokumentowane w pliku `docs/wsparcie_ai.md` oraz w sekcji „Wsparcie AI" sprawozdania.

## Autor

Patryk Dziki 179480
