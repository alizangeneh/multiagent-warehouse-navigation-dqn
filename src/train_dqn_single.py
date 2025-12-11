import csv
import os
from typing import Optional

import numpy as np

from .config_utils import load_configs
from .environment import WarehouseEnv
from .replay_buffer import ReplayBuffer
from .dqn_agent import DQNAgent


def state_to_vector_single(state: tuple[int, int], cfg) -> np.ndarray:
    r, c = state
    return np.array(
        [
            r / (cfg.height - 1),
            c / (cfg.width - 1),
        ],
        dtype=np.float32,
    )


def linear_epsilon(step: int, cfg) -> float:
    fraction = min(1.0, step / cfg.epsilon_decay_steps)
    return cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def train_single(
    log_dir: str = "logs",
    checkpoint_dir: str = "checkpoints",
    config_path: str = "config.yaml",
) -> None:
    env_cfg, dqn_cfg = load_configs(config_path=config_path)

    env = WarehouseEnv(env_cfg)

    state_dim = 2
    action_dim = len(WarehouseEnv.ACTIONS)

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        gamma=dqn_cfg.gamma,
        lr=dqn_cfg.lr,
    )

    buffer = ReplayBuffer(capacity=dqn_cfg.buffer_size, seed=dqn_cfg.seed)

    _ensure_dir(log_dir)
    _ensure_dir(checkpoint_dir)

    log_path = os.path.join(log_dir, "single_dqn_log.csv")
    ckpt_path = os.path.join(checkpoint_dir, "single_agent_dqn.pt")

    global_step = 0
    returns: list[float] = []

    with open(log_path, "w", newline="", encoding="utf-8") as f_log:
        writer = csv.writer(f_log)
        writer.writerow(["episode", "return", "steps", "epsilon", "last_loss"])

        for ep in range(dqn_cfg.num_episodes):
            state = env.reset()
            state_vec = state_to_vector_single(state, env_cfg)
            done = False
            ep_return = 0.0
            steps = 0
            last_loss: Optional[float] = None

            while not done and steps < dqn_cfg.max_steps_per_episode:
                epsilon = linear_epsilon(global_step, dqn_cfg)
                action = agent.select_action(state_vec, epsilon)
                next_state, reward, done = env.step(action)
                next_state_vec = state_to_vector_single(next_state, env_cfg)

                buffer.push(state_vec, action, reward, next_state_vec, done)
                state_vec = next_state_vec

                ep_return += reward
                steps += 1
                global_step += 1

                if len(buffer) >= dqn_cfg.min_buffer_size:
                    batch = buffer.sample(dqn_cfg.batch_size)
                    loss = agent.update(batch)
                    last_loss = loss

                    if global_step % dqn_cfg.target_update_freq == 0:
                        agent.update_target()

            returns.append(ep_return)

            writer.writerow([ep + 1, ep_return, steps, epsilon, last_loss or ""])
            f_log.flush()

            if (ep + 1) % 20 == 0:
                last_n = 20
                avg_ret = sum(returns[-last_n:]) / min(len(returns), last_n)
                print(
                    f"[Single] Episode {ep+1:4d} | "
                    f"avg return (last {last_n}) = {avg_ret:7.3f}"
                )

    agent.save_checkpoint(ckpt_path)
    print(f"Single-agent DQN training finished. Checkpoint saved to {ckpt_path}")
    print(f"Training log saved to {log_path}")


if __name__ == "__main__":
    train_single()
