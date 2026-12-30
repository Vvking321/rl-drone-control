# Stan projektu i ustalenia

Plik zbiera najważniejsze decyzje, stan prac i listę rzeczy do zrobienia, żeby w każdej kolejnej sesji (także z innym modelem AI) dało się szybko odtworzyć kontekst. Stan na: 2026-12-30.

## 1. Kontekst

**Przedmiot:** Uczenie się ze wzmocnieniem (WEiI PRz, 2026/2027). Projekt indywidualny, oceniany na 50 pkt:
pomysł i trafność RL (8), formalizacja (10), środowisko i agent bazowy (8), algorytm RL (10), eksperymenty i analiza (8), raport, repozytorium, commity i obrona (6).

**Etapy kontrolne:** E1 (temat, repozytorium, formalizacja), E2 (środowisko, agent bazowy, plan eksperymentów, pierwsza działająca wersja), E3 do P6 (finalny projekt, raport, eksperymenty), E4 w P7 (poprawki). Spóźnienie: −10 pkt za każdy rozpoczęty tydzień.

**Oddawanie:** PDF z raportu o nazwie `projekt__uszw__[indeks]__[nazwisko]__[imie].pdf`. Pierwsza działająca wersja (rozdziały 1–4 + wstępny 5) miała termin 2026-12-18.

**Wsparcie AI:** obowiązkowa sekcja w raporcie (data, narzędzie/model, cel, zakres, transkrypt lub link, co zostało sprawdzone/zmienione). Brak dokumentacji obniża ocenę.

**Powiązanie z inżynierką:** roboczy temat pracy inżynierskiej to „Zastosowanie uczenia ze wzmocnieniem do sterowania autonomicznym dronem w środowisku symulacyjnym z wykorzystaniem ROS 2". Planowany stos: Ubuntu 24.04, ROS 2 Jazzy, PX4 + Gazebo Harmonic, trening RL np. w gym-pybullet-drones (Stable-Baselines3), opcjonalnie Crazyflie z Crazyswarm2. Projekt z przedmiotu jest wstępem do inżynierki, która ma być rozwijana na magisterkę.

## 2. Założenia projektu (wariant A, obecny)

- Dron 1D (tylko pion) jako punkt materialny; wiatr jako losowe zakłócenie przyspieszenia; liniowy model zużycia baterii.
- Obserwacja `[e, v, b, u]` (błąd wysokości, prędkość, bateria, ciąg); wiatr niewidoczny dla agenta.
- Akcje: 0 zmniejsz ciąg, 1 utrzymaj, 2 zwiększ (krok 0,05, ciąg obcinany do [0, 1]).
- Nagroda: kara za błąd wysokości, kara za energię, bonus za strefę docelową (|e| ≤ 0,1 m i |v| ≤ 0,2 m/s), kara 100 za porażkę.
- Koniec epizodu: rozbicie, |e| > 5 m, pusta bateria (porażki, `terminated`) lub 400 kroków (`truncated`).
- Sukces epizodu: bez porażki i co najmniej 80% kroków w strefie.
- Agenci bazowi: losowy, progowy, PID (uczciwie dostrojony). Agent uczący się: Q-learning tablicowy. DQN opcjonalnie.
- PID jest silnym punktem odniesienia; celem nie jest wykazanie przewagi RL, tylko zbadanie, jak blisko i jakim kosztem dochodzi agent uczący się.

## 3. Co jest zrobione

| Element | Plik | Uwagi |
|---|---|---|
| Środowisko | `src/env.py` | `DroneAltitudeEnv` (Gymnasium), parametry w tabeli rozdziału 4 raportu |
| Testy środowiska | `scripts/test_env.py` | 12/12 testów zaliczonych |
| Agenci bazowi | `src/agents/baselines.py` | losowy, progowy, PID (kp=0,30, ki=0, kd=0,25) |
| Metryki | `src/evaluate.py` | zwrot, sukces, porażki, % kroków w strefie, energia |
| Strojenie PID | `experiments/tune_pid.py` | siatka 60 kombinacji, ziarna 0–49 |
| Ocena bazowych | `experiments/run_baselines.py` | 100 epizodów, ziarna 1000–1099 |
| Q-learning | `src/agents/qlearning.py`, `experiments/train_qlearning.py` | 10 000 epizodów, α=0,1, γ=0,99, ε 1→0,05 przez 70% |
| Wizualizacja | `viz/` | aplikacja PySide6 z innej sesji, do przejrzenia |
| Raport | `report/raport.tex` | rozdziały 1–5 wypełnione, 6–9 to jeszcze szablon |

**Podział ziaren losowych:** strojenie PID 0–49, uczenie od 10 000 wzwyż, ewaluacja wszystkich agentów 1000–1099.

**Wyniki pierwszej wersji (100 epizodów ewaluacji):**

| Agent | Średni zwrot | Sukces | Porażki | W strefie |
|---|---|---|---|---|
| losowy | −126,2 | 0% | 100% | 3% |
| progowy | −146,9 | 0% | 6% | 4% |
| PID | 337,8 | 100% | 0% | 92% |
| Q-learning (seed 0) | 260,8 | 68% | 0% | 82% |

Obserwacje: wynik Q-learningu mocno zależy od ziarna (np. seed 1: 0% sukcesów, 69% w strefie); składnik energii prawie nie różnicuje strategii (wszyscy zużywają ok. 0,5 baterii, bo zawis wymaga stałego ciągu).

## 4. Do zrobienia

1. **Sekcja „Wsparcie AI" w raporcie** (tabela nadal ma „Do uzupełnienia") oraz daty i modele w `docs/wsparcie_ai.md`. Uwzględnić też sesję, w której powstała aplikacja `viz/`.
2. **Przywrócić w rozdziale 2 zdanie**, że PID jest silnym punktem odniesienia, a celem jest zbadanie, jak blisko dochodzi agent RL.
3. **Eksperymenty z rozdziału 5** (E1–E6), każdy wariant z 5 ziarnami (0–4): porównanie agentów, liczba epizodów, dyskretyzacja, α i γ, siła wiatru, waga energii.
4. **Wariant B z baterią** (rozszerzenie, wariant A zostaje bez zmian):
   - nieliniowe zużycie energii, np. ∝ u^1,5 (szarpanie ciągiem kosztuje więcej),
   - spadek ciągu przy rozładowaniu (bateria musi być w obserwacji i dyskretyzacji),
   - mała bateria i bezpieczne lądowanie: nagroda za kroki w strefie, bonus za łagodne lądowanie, kara za upadek z pustą baterią; agent sam decyduje, kiedy zejść.
   Uzasadnienie: daje decyzję długoterminową, której PID nie planuje (odpowiedź na pytanie „po co RL?"). Kolejność: najpierw dwa pierwsze elementy, potem lądowanie. Wymaga aktualizacji rozdziałów 2–5 raportu.
5. **Przejrzeć aplikację `viz/`** i uruchomić `viz/sprawdz_zgodnosc.py`; zdecydować, czy wchodzi do raportu lub na obronę (np. GIF „PID kontra Q-learning").
6. **Rozdziały 6–8 raportu:** wyniki, analiza i wnioski, instrukcja uruchomienia.
7. Nie commitować folderu `Claude outputs/` ani `report/raport.pdf` (dane osobowe w publicznym repozytorium).

## 5. Ściąga techniczna (Windows)

```
.venv\Scripts\activate
python scripts/test_env.py
python experiments/run_baselines.py
python experiments/train_qlearning.py
cd report
pdflatex raport.tex
pdflatex raport.tex
```

Raport kompilować dwa razy (spis treści i odwołania). `latexmk` w MiKTeX-u wymaga Perla, dlatego używamy `pdflatex`.
