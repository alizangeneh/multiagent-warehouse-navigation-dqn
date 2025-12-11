from .config import WarehouseConfig
from .environment import MultiAgentWarehouseEnv
from .dqn_agent import DQNAgent
from .train_dqn_multi import state_to_vector_multi


def greedy_rollout_multi(
    agent_a: DQNAgent,
    agent_b: DQNAgent,
    env: MultiAgentWarehouseEnv,
    cfg: WarehouseConfig,
) -> None:
    state_joint = env.reset()
    obs_a = state_to_vector_multi(state_joint, cfg, agent_id=0)
    obs_b = state_to_vector_multi(state_joint, cfg, agent_id=1)
    done = False
    total_reward = 0.0
    trajectory = [state_joint]

    while not done:
        action_a = agent_a.select_action(obs_a, epsilon=0.0)
        action_b = agent_b.select_action(obs_b, epsilon=0.0)

        next_state_joint, (reward_a, reward_b), done = env.step(
            (action_a, action_b)
        )

        next_obs_a = state_to_vector_multi(next_state_joint, cfg, agent_id=0)
        next_obs_b = state_to_vector_multi(next_state_joint, cfg, agent_id=1)

        total_reward += reward_a  # team reward
        trajectory.append(next_state_joint)

        obs_a = next_obs_a
        obs_b = next_obs_b

        if len(trajectory) > cfg.max_steps_per_episode:
            break

    print("Multi-agent greedy trajectory (A, B):")
    print(" -> ".join(str(p) for p in trajectory))
    print(f"Total team reward: {total_reward:.3f}")
    print("Final grid:")
    env.render()
