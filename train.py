import sys

import gymnasium as gym
import numpy as np

from config import ENV_ID, ENV_KWARGS, TOTAL_STEPS, TRAIN_SEED, EVAL_STEPS_INTERVAL, SNAPSHOT_STEPS_INTERVAL, RANDOM_ENV
from agents.random_agent import RandomAgent
from utils import append_csv, create_run_dir, evaluate, save_snapshot, save_best, plot_run, set_global_seed

def train(run_name):
    # set seed and create run folder
    set_global_seed(TRAIN_SEED)
    run_dir = create_run_dir(run_name)
    
    # init env and agent
    env = gym.make(ENV_ID, render_mode="human" ,**ENV_KWARGS) # zmienic na render_mode=None
    eval_env = gym.make(ENV_ID, **ENV_KWARGS)
    agent = RandomAgent() # <---- Tutaj podmianka agenta na innego do treningu
    
    # restart env and help variables
    state, _ = env.reset(seed=TRAIN_SEED)
    reward_sum_episode = 0.0
    reward_sum_episodes = []
    best_val_mean = -np.inf
    
    # main training loop
    try:
        for step in range(1, TOTAL_STEPS + 1):
            # choose action and perform step in env
            action = agent.act(state)
            state, reward, terminated, truncated, _ = env.step(action)
            reward_sum_episode += reward
            
            # end of episode
            if terminated or truncated:
                reward_sum_episodes.append(reward_sum_episode)
                episode = len(reward_sum_episodes)
                append_csv(run_dir / "train_rewards.csv", step=step, episode=episode, reward=reward_sum_episode)
                print(f"step: {step}, episode: {episode}, episode reward: {reward_sum_episode:.1f}")
                state, _ = env.reset(seed=None if RANDOM_ENV else TRAIN_SEED)
                reward_sum_episode = 0.0
                
            # validation
            if step % EVAL_STEPS_INTERVAL == 0:
                val_rewards = evaluate(agent, eval_env)
                val_mean, val_std = float(np.mean(val_rewards)), float(np.std(val_rewards))
                append_csv(run_dir / "val_rewards.csv", step=step, mean=val_mean, std=val_std)
                print(f"[VAL] step: {step}, mean: {val_mean:.1f}, std: {val_std:.1f}")
                if val_mean > best_val_mean:
                    best_val_mean = val_mean
                    save_best(agent, run_dir, step, val_mean)
                    print(f"[BEST] step: {step}, val mean: {val_mean:.1f}")
                
            # snapshot
            if step % SNAPSHOT_STEPS_INTERVAL == 0:
                save_snapshot(agent, run_dir, step)
                print(f"[SNAPSHOT] step: {step}")
                
            
    except KeyboardInterrupt:
        print(f"\nPrzerwano po {len(reward_sum_episodes)} epizodach.")
    finally:
        env.close()
        eval_env.close()

    plot_run(run_dir)
    return reward_sum_episodes

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Użycie: python train.py nazwa_runu")
    train(sys.argv[1])