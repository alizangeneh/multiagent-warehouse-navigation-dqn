from dataclasses import dataclass
from typing import Tuple


@dataclass
class WarehouseConfig:
    width: int = 7
    height: int = 7
    start_a: Tuple[int, int] = (0, 0)
    start_b: Tuple[int, int] = (0, 6)
    goal: Tuple[int, int] = (6, 3)
    obstacles: Tuple[Tuple[int, int], ...] = (
        (1, 1), (1, 2), (1, 3),
        (3, 3), (3, 4),
        (5, 1), (5, 2)
    )
    step_penalty: float = -0.1
    collision_penalty: float = -1.0
    agent_collision_penalty: float = -2.0
    goal_reward: float = 10.0
    max_steps_per_episode: int = 200


@dataclass
class DQNConfig:
    # Training hyperparameters
    num_episodes: int = 600
    max_steps_per_episode: int = 200

    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50000
    min_buffer_size: int = 1000

    # Epsilon-greedy exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50000

    # Target network
    target_update_freq: int = 1000

    seed: int = 0
