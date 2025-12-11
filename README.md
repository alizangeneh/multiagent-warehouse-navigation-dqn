Reinforcement Learning for Single- and Multi-Agent Warehouse Navigation (DQN, PyTorch)

This project is a research-oriented reinforcement learning framework for autonomous robot navigation in a warehouse-like grid environment. It contains two versions of the environment: a single-agent setting and a cooperative two-agent (multi-agent) setting. Both use Deep Q-Networks implemented in PyTorch. The design is modular, extendable, and suitable for use in a PhD application portfolio in AI, reinforcement learning, robotics, and multi-agent systems.

Project Structure

warehouse-rl-navigation-dqn/
src/
config.py
config_utils.py
environment.py
dqn_model.py
replay_buffer.py
dqn_agent.py
train_dqn_single.py
train_dqn_multi.py
rollout_single.py
rollout_multi.py

tests/
test_environment_single.py
test_environment_multi.py
test_replay_buffer.py
test_dqn_agent.py
test_single_agent_training_step.py

notebooks/
warehouse_rl_analysis.ipynb

config.yaml
logs/
checkpoints/
README.md
requirements.txt
LICENSE

Installation

Install the dependencies with:
pip install -r requirements.txt

Running Single-Agent DQN

Train the single-agent system using:
python -m src.train_dqn_single

This command:
Loads hyperparameters from config.yaml,
Trains the DQN,
Logs all statistics to logs/single_dqn_log.csv,
Saves the model checkpoint in checkpoints/single_agent_dqn.pt.

Running Multi-Agent DQN

Train the two-agent cooperative system using:
python -m src.train_dqn_multi

This command:
Trains two independent DQN agents sharing a team reward,
Logs statistics to logs/multi_dqn_log.csv,
Saves agent checkpoints to multi_agent_dqn_A.pt and multi_agent_dqn_B.pt.

Analysis Notebook

Open the notebook using:
jupyter notebook notebooks/warehouse_rl_analysis.ipynb

The notebook can read CSV logs, plot episode returns, and be extended to show value heatmaps or trajectory visualisations.

Configuration via config.yaml

All hyperparameters and environment settings are stored in config.yaml. The system loads that file automatically through config_utils.py. You can change grid dimensions, start positions, rewards, penalties, episode limits, learning rate, batch size, replay buffer size, exploration schedule, and target-network update intervals.

Testing

Run all tests using:
pytest

The included tests check:
Single-agent environment behaviour,
Multi-agent environment interaction,
Replay buffer sampling and structure,
DQN agent forward pass and update correctness,
A minimal integration test covering a real training step.

Research Motivation

This project demonstrates the core mechanics of deep reinforcement learning:
sequential decision-making,
sparse reward navigation,
temporal-difference learning with replay buffers,
stabilisation using target networks,
multi-agent coordination via shared rewards and penalties.

It can be extended toward:
Double DQN or Dueling DQN,
Policy-gradient algorithms like PPO,
Centralised training with decentralised execution,
Communication between agents,
Curriculum learning in larger warehouse grids.

Author

Ali Zangeneh
M.Eng. in Information Technology (Artificial Intelligence)
B.Eng. in Computer Engineering
8+ years of IT engineering, teaching, and system administration experience
GitHub: https://github.com/alizangeneh

Email: engineer.zangeneh@gmail.com

ORCID: https://orcid.org/0009-0002-5184-0571

License

MIT License