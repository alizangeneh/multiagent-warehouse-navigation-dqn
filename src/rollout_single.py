import numpy as np
from .config import WarehouseConfig
from .environment import WarehouseEnv
from .dqn_agent import DQNAgent
from .train_dqn_single import state_to_vector_single


def greedy_rollout_single(
    agent: DQNAgent,
    env: WarehouseEnv,
    cfg: WarehouseConfig,
) -> None:
    state = env.reset()
    state_vec = state_to_vector_single(state, cfg)
    done = False
    total_reward = 0.0
    path = [state]

    while not done:
        action = agent.select_action(state_vec, epsilon=0.0)  # purely greedy
        next_state, reward, done = env.step(action)
        next_state_vec = state_to_vector_single(next_state, cfg)

        total_reward += reward
        path.append(next_state)
        state_vec = next_state_vec

        if len(path) > cfg.max_steps_per_episode:
            break

    print("Single-agent greedy trajectory:")
    print(" -> ".join(str(p) for p in path))
    print(f"Total reward: {total_reward:.3f}")
