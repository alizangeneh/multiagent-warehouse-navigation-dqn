import os
from typing import Tuple

import yaml

from .config import WarehouseConfig, DQNConfig


def load_configs(config_path: str = "config.yaml") -> Tuple[WarehouseConfig, DQNConfig]:
    """
    Load WarehouseConfig and DQNConfig.
    If config.yaml exists, override default dataclass values with it.
    """
    env_cfg = WarehouseConfig()
    dqn_cfg = DQNConfig()

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        env_data = data.get("warehouse", {})
        dqn_data = data.get("dqn", {})

        for key, value in env_data.items():
            if hasattr(env_cfg, key):
                setattr(env_cfg, key, value)

        for key, value in dqn_data.items():
            if hasattr(dqn_cfg, key):
                setattr(dqn_cfg, key, value)

    return env_cfg, dqn_cfg
