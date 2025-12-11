from collections import deque
from typing import Deque, Tuple, List
import random
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.buffer: Deque[
            Tuple[np.ndarray, int, float, np.ndarray, float]
        ] = deque(maxlen=capacity)
        random.seed(seed)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((state, action, reward, next_state, float(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_arr = np.stack(states).astype(np.float32)
        next_states_arr = np.stack(next_states).astype(np.float32)
        actions_arr = np.array(actions, dtype=np.int64)
        rewards_arr = np.array(rewards, dtype=np.float32)
        dones_arr = np.array(dones, dtype=np.float32)

        return states_arr, actions_arr, rewards_arr, next_states_arr, dones_arr

    def __len__(self) -> int:
        return len(self.buffer)
