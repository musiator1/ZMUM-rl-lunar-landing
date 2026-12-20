from pathlib import Path

import gymnasium.envs.box2d.lunar_lander as lunar_lander

# --- ŚCIEŻKI ---
ROOT_DIR = Path(__file__).resolve().parent
RUNS_DIR = ROOT_DIR / "runs"

# --- ŚRODOWISKO ---
RANDOM_ENV = True

ENV_ID = "LunarLander-v3"
if RANDOM_ENV:
    ENV_KWARGS = {
        "gravity": -10.0,           # od 0 do -12
        "enable_wind": False,       # wiatr włączony/wyłączony
        "wind_power": 15.0,         # siła wiatru liniowego, zalecane 0-20, domyślnie 15
        "turbulence_power": 1.5,    # siła wiatru obrotowego, zalecane 0-2, domyślnie 1.5
        "max_episode_steps": 1000,  # limit kroków epizodu
    }
    lunar_lander.INITIAL_RANDOM = 1000 # Domyślnie 1000
else:
    ENV_KWARGS = {
        "gravity": -10.0,           # od 0 do -12
        "enable_wind": False,       # wiatr włączony/wyłączony
        "wind_power": 0.0,          # siła wiatru liniowego, zalecane 0-20, domyślnie 15
        "turbulence_power": 0,      # siła wiatru obrotowego, zalecane 0-2, domyślnie 1.5
        "max_episode_steps": 1000,  # limit kroków epizodu
    }
    lunar_lander.INITIAL_RANDOM = 0 # Domyślnie 1000


# --- PĘTLA TRENINGOWA ---
TRAIN_SEED = 0
if RANDOM_ENV:
    VAL_SEEDS = list(range(1, 31))
    TEST_SEEDS = list(range(31, 101))
else:
    VAL_SEEDS = [TRAIN_SEED]    # wszystkie epizody są identyczne, więc jeden wystarczy
    TEST_SEEDS = [TRAIN_SEED]

TOTAL_STEPS = 1000
SNAPSHOT_STEPS_INTERVAL = 500
EVAL_STEPS_INTERVAL = 300