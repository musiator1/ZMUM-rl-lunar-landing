import csv
import json
import random

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from config import RUNS_DIR, VAL_SEEDS

# --- SAVING RESULTS ---
def create_run_dir(run_name):
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=False)  # błąd, jeśli run już istnieje
    return run_dir

def append_csv(path, **row):
    """Dopisuje jeden wiersz do CSV, nagłówek tworzy przy pierwszym zapisie."""
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(row)
        
def save_snapshot(agent, run_dir, step):
    path = run_dir / "snapshots" / f"step_{step:07d}"
    path.mkdir(parents=True, exist_ok=True)
    agent.save(path)
    
    
def save_best(agent, run_dir, step, val_mean):
    path = run_dir / "best"
    path.mkdir(exist_ok=True)
    agent.save(path)
    (path / "info.json").write_text(json.dumps({"step": step, "val_mean": val_mean}, indent=2))
    
# --- EVALUATE MODEL ON VALIDATION SEEDS ---
def evaluate(agent, env):
    """Jeden epizod na każdy seed, bez eksploracji. Zwraca listę sum nagród."""
    rewards = []
    for seed in VAL_SEEDS:
        state, _ = env.reset(seed=seed)
        reward_sum = 0.0
        done = False
        while not done:
            action = agent.act(state, deterministic=True)
            state, reward, terminated, truncated, _ = env.step(action)
            reward_sum += reward
            done = terminated or truncated
        rewards.append(reward_sum)
    return rewards

# --- PLOT CHARTS FROM SINGLE RUN ---
def plot_run(run_dir, smooth=20):
    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(12, 4))

    train_path = run_dir / "train_rewards.csv"
    if train_path.exists():
        df = pd.read_csv(train_path)
        ax_train.plot(df["step"], df["reward"], alpha=0.3, label="epizod")
        ax_train.plot(df["step"], df["reward"].rolling(smooth, min_periods=1).mean(), label=f"średnia ({smooth} epizodów)")
        ax_train.legend()

    val_path = run_dir / "val_rewards.csv"
    if val_path.exists():
        df = pd.read_csv(val_path)
        ax_val.plot(df["step"], df["mean"], marker="o")
        ax_val.fill_between(df["step"], df["mean"] - df["std"], df["mean"] + df["std"], alpha=0.2)

    for ax, title in ((ax_train, "Trening"), (ax_val, "Walidacja (średnia ± std)")):
        ax.axhline(200, color="gray", ls="--", lw=1)  # próg "rozwiązane"
        ax.set_title(title)
        ax.set_xlabel("krok")
        ax.set_ylabel("suma nagród")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(run_dir / "plot.png", dpi=150)
    plt.show()
    
# --- SET RANDOM SEED ---
def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass  # projekt bez PyTorcha też zadziała