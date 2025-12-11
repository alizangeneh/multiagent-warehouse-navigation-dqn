import csv
import os
from typing import Optional

import numpy as np

from .config_utils import load_configs
from .config import WarehouseConfig, DQNConfig
from .environment import MultiAgentWarehouseEnv
from .replay_buffer import ReplayBuffer
from .dqn_agent import DQNAgent


def state_to_vector_multi(
    state_joint: tuple[tuple[int, int], tuple[int, int]],
    cfg: WarehouseConfig,
    agent_id: int,
) -> np.ndarray:
    (ra, ca), (rb, cb) = state_joint
    if agent_id == 0:
        own_r, own_c = ra, ca
        other_r, other_c = rb, cb
    else:
        own_r, own_c = rb, cb
        other_r, other_c = ra, ca

    return np.array(
        [
            own_r / (cfg.height - 1),
            own_c / (cfg.width - 1),
            other_r / (cfg.height - 1),
            other_c / (cfg.width - 1),
        ],
        dtype=np.float32,
    )


def linear_epsilon(step: int, cfg: DQNConfig) -> float:
    fraction = min(1.0, step / cfg.epsilon_decay_steps)
    return cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def train_multi(
    log_dir: str = "logs",
    checkpoint_dir: str = "checkpoints",
    config_path: str = "config.yaml",
) -> None:
    env_cfg, dqn_cfg = load_configs(config_path=config_path)

    env = MultiAgentWarehouseEnv(env_cfg)

    state_dim = 4
    action_dim = len(MultiAgentWarehouseEnv.ACTIONS)

    agent_a = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        gamma=dqn_cfg.gamma,
        lr=dqn_cfg.lr,
    )
    agent_b = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        gamma=dqn_cfg.gamma,
        lr=dqn_cfg.lr,
    )

    buffer_a = ReplayBuffer(capacity=dqn_cfg.buffer_size, seed=dqn_cfg.seed)
    buffer_b = ReplayBuffer(capacity=dqn_cfg.buffer_size, seed=dqn_cfg.seed + 1)

    _ensure_dir(log_dir)
    _ensure_dir(checkpoint_dir)

    log_path = os.path.join(log_dir, "multi_dqn_log.csv")
    ckpt_a = os.path.join(checkpoint_dir, "multi_agent_dqn_A.pt")
    ckpt_b = os.path.join(checkpoint_dir, "multi_agent_dqn_B.pt")

    global_step = 0
    returns: list[float] = []

    with open(log_path, "w", newline="", encoding="utf-8") as f_log:
        writer = csv.writer(f_log)
        writer.writerow(
            ["episode", "team_return", "steps", "epsilon", "last_loss_a", "last_loss_b"]
        )

        for ep in range(dqn_cfg.num_episodes):
            state_joint = env.reset()
            obs_a = state_to_vector_multi(state_joint, env_cfg, agent_id=0)
            obs_b = state_to_vector_multi(state_joint, env_cfg, agent_id=1)

            done = False
            ep_return = 0.0
            steps = 0
            last_loss_a: Optional[float] = None
            last_loss_b: Optional[float] = None

            while not done and steps < dqn_cfg.max_steps_per_episode:
                epsilon = linear_epsilon(global_step, dqn_cfg)

                action_a = agent_a.select_action(obs_a, epsilon)
                action_b = agent_b.select_action(obs_b, epsilon)

                next_state_joint, (reward_a, reward_b), done = env.step(
                    (action_a, action_b)
                )

                next_obs_a = state_to_vector_multi(
                    next_state_joint, env_cfg, agent_id=0
                )
                next_obs_b = state_to_vector_multi(
                    next_state_joint, env_cfg, agent_id=1
                )

                buffer_a.push(obs_a, action_a, reward_a, next_obs_a, done)
                buffer_b.push(obs_b, action_b, reward_b, next_obs_b, done)

                obs_a = next_obs_a
                obs_b = next_obs_b

                ep_return += reward_a
                steps += 1
                global_step += 1

                if len(buffer_a) >= dqn_cfg.min_buffer_size:
                    batch_a = buffer_a.sample(dqn_cfg.batch_size)
                    last_loss_a = agent_a.update(batch_a)

                if len(buffer_b) >= dqn_cfg.min_buffer_size:
                    batch_b = buffer_b.sample(dqn_cfg.batch_size)
                    last_loss_b = agent_b.update(batch_b)

                if global_step % dqn_cfg.target_update_freq == 0:
                    agent_a.update_target()
                    agent_b.update_target()

            returns.append(ep_return)

            writer.writerow(
                [
                    ep + 1,
                    ep_return,
                    steps,
                    epsilon,
                    last_loss_a or "",
                    last_loss_b or "",
                ]
            )
            f_log.flush()

            if (ep + 1) % 20 == 0:
                last_n = 20
                avg_ret = sum(returns[-last_n:]) / min(len(returns), last_n)
                print(
                    f"[Multi] Episode {ep+1:4d} | "
                    f"avg team return (last {last_n}) = {avg_ret:7.3f}"
                )

    agent_a.save_checkpoint(ckpt_a)
    agent_b.save_checkpoint(ckpt_b)

    print("Multi-agent DQN training finished.")
    print(f"Checkpoints saved to {ckpt_a} and {ckpt_b}")
    print(f"Training log saved to {log_path}")


if __name__ == "__main__":
    train_multi()
