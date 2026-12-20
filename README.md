## Instalacja

```
pip install swig
pip install -r requirements.txt
```

## Szybki start

```
python train.py nazwa_runu
```

Domyślnie trenuje agent losowy (`RandomAgent`), więc służy to głównie do sprawdzenia, że wszystko działa.
Nazwa runu musi być unikalna, bo przy zajętej nazwie skrypt przerwie się z błędem.
Ctrl+C bezpiecznie kończy trening, a wykres powstaje z danych zebranych do tego momentu.

Podgląd gry: w `train.py` środowisko tworzone jest z `render_mode="human"`, co otwiera okno,
ale ogranicza tempo do 50 klatek na sekundę. Do prawdziwego treningu ustaw `render_mode=None`.

## Pliki

```
config.py                ustawienia projektu
train.py                 pętla treningowa
utils.py                 zapis wyników, walidacja, wykres
agents/base_agent.py     klasa abstrakcyjna agenta
agents/random_agent.py   przykładowy agent
runs/                    wyniki treningów (w .gitignore)
```

## Dodawanie agenta

1. Skopiuj `agents/random_agent.py` i dziedzicz po `Agent`. Hiperparametry to argumenty `__init__`.
2. Zaimplementuj `act(state, deterministic)`, `save(path)` i `load(path)` (opisy w `base_agent.py`).
3. W `train.py` podmień `agent = RandomAgent()` i dopisz w pętli własne wywołania uczenia.

## Konfiguracja (`config.py`)

Najczęściej zmieniane:
- `RANDOM_ENV`: `True` flaga przełączająca środowisko na losowe. Proponuje sprawdzać czy agent wogóle działą na deterministycznym,
a potem zmieniać na losowe.
- `TOTAL_STEPS`: budżet kroków treningu.
- `SNAPSHOT_STEPS_INTERVAL`, `EVAL_STEPS_INTERVAL`: co ile kroków snapshot i walidacja.
- `ENV_KWARGS`: grawitacja, wiatr, siła turbulencji, limit kroków epizodu.

## Wyniki (`runs/<nazwa>/`)

```
train_rewards.csv    krok, epizod, suma nagród
val_rewards.csv      krok, średnia i odchylenie z walidacji
snapshots/step_*/    snapshoty modelu
best/                najlepszy model wg walidacji + info.json
plot.png             wykres treningu i walidacji
```