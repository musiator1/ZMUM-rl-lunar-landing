import pickle
import random

from agents.base import Agent
from config import TRAIN_SEED

class RandomAgent(Agent):
    def __init__(self, seed=TRAIN_SEED):
        self.rng = random.Random(seed)
        
    def act(self, state, deterministic=False):
        return self.rng.randint(0, 3)
    
    def save(self, path):
        with open(path / "rng_state.pkl", "wb") as f:
            pickle.dump(self.rng.getstate(), f)
    
    def load(self, path):
        with open(path / "rng_state.pkl", "rb") as f:
            self.rng.setstate(pickle.load(f))