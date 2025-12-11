from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass


@dataclass
class Position:
    row: int
    col: int


class WarehouseEnv:
    """
    Single-agent warehouse grid environment.
    Agent starts at cfg.start_a and must reach cfg.goal.
    """

    ACTIONS: Dict[int, Tuple[int, int]] = {
        0: (-1, 0),   # up
        1: (0, 1),    # right
        2: (1, 0),    # down
        3: (0, -1),   # left
    }

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.obstacles = set(cfg.obstacles)
        self.state: Tuple[int, int] = cfg.start_a
        self.step_count: int = 0

    def reset(self) -> Tuple[int, int]:
        self.state = self.cfg.start_a
        self.step_count = 0
        return self.state

    def step(self, action: int):
        self.step_count += 1
        r, c = self.state
        dr, dc = self.ACTIONS[action]
        nr, nc = r + dr, c + dc

        reward = self.cfg.step_penalty
        done = False

        # Out of bounds
        if not (0 <= nr < self.cfg.height and 0 <= nc < self.cfg.width):
            reward += self.cfg.collision_penalty
            next_state = self.state
        # Hit obstacle
        elif (nr, nc) in self.obstacles:
            reward += self.cfg.collision_penalty
            next_state = self.state
        else:
            next_state = (nr, nc)

        # Reach goal
        if next_state == self.cfg.goal:
            reward += self.cfg.goal_reward
            done = True

        # Episode timeout
        if self.step_count >= self.cfg.max_steps_per_episode:
            done = True

        self.state = next_state
        return next_state, reward, done

    def render(self, value_fn: Optional[List[List[float]]] = None) -> None:
        out = ""
        for r in range(self.cfg.height):
            row_str = []
            for c in range(self.cfg.width):
                pos = (r, c)
                if pos == self.cfg.start_a:
                    ch = "A"
                elif pos == self.cfg.goal:
                    ch = "G"
                elif pos in self.obstacles:
                    ch = "#"
                else:
                    ch = "."
                if value_fn is not None and ch not in ["A", "G", "#"]:
                    v = value_fn[r][c]
                    row_str.append(f"{v:5.1f}")
                else:
                    row_str.append(f"  {ch}  ")
            out += " ".join(row_str) + "\n"
        print(out)


class MultiAgentWarehouseEnv:
    """
    Two-agent cooperative environment.
    Agent A starts at cfg.start_a, Agent B at cfg.start_b, shared goal cfg.goal.
    Both receive the same reward (shared team reward).
    """

    ACTIONS: Dict[int, Tuple[int, int]] = WarehouseEnv.ACTIONS

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.obstacles = set(cfg.obstacles)
        self.state_a: Tuple[int, int] = cfg.start_a
        self.state_b: Tuple[int, int] = cfg.start_b
        self.step_count: int = 0

    def reset(self):
        self.state_a = self.cfg.start_a
        self.state_b = self.cfg.start_b
        self.step_count = 0
        return (self.state_a, self.state_b)

    def step(self, actions: Tuple[int, int]):
        """
        actions: (action_a, action_b)
        Returns:
            next_state: ((ra, ca), (rb, cb))
            rewards: (reward_a, reward_b)  (team reward, same for both)
            done: bool
        """
        self.step_count += 1
        action_a, action_b = actions

        ra, ca = self.state_a
        rb, cb = self.state_b

        dra, dca = self.ACTIONS[action_a]
        drb, dcb = self.ACTIONS[action_b]

        nra, nca = ra + dra, ca + dca
        nrb, ncb = rb + drb, cb + dcb

        reward = self.cfg.step_penalty
        done = False

        # Helper to validate move for each agent
        def next_pos_or_stay(r, c, nr, nc):
            if not (0 <= nr < self.cfg.height and 0 <= nc < self.cfg.width):
                return (r, c), self.cfg.collision_penalty
            if (nr, nc) in self.obstacles:
                return (r, c), self.cfg.collision_penalty
            return (nr, nc), 0.0

        next_a, penalty_a = next_pos_or_stay(ra, ca, nra, nca)
        next_b, penalty_b = next_pos_or_stay(rb, cb, nrb, ncb)
        reward += penalty_a + penalty_b

        # Collision between agents (same cell)
        if next_a == next_b:
            reward += self.cfg.agent_collision_penalty
            # Optional: send them back to previous positions
            next_a = self.state_a
            next_b = self.state_b

        # Reaching goal: if at least one agent reaches goal → team reward
        reached_goal = (next_a == self.cfg.goal) or (next_b == self.cfg.goal)
        if reached_goal:
            reward += self.cfg.goal_reward
            done = True

        if self.step_count >= self.cfg.max_steps_per_episode:
            done = True

        self.state_a = next_a
        self.state_b = next_b
        next_state = (self.state_a, self.state_b)

        # Cooperative setting: both get the same team reward
        return next_state, (reward, reward), done

    def render(self) -> None:
        out = ""
        for r in range(self.cfg.height):
            row_str = []
            for c in range(self.cfg.width):
                pos = (r, c)
                if pos == self.state_a and pos == self.state_b:
                    ch = "X"   # both on same cell (rare)
                elif pos == self.state_a:
                    ch = "A"
                elif pos == self.state_b:
                    ch = "B"
                elif pos == self.cfg.goal:
                    ch = "G"
                elif pos in self.obstacles:
                    ch = "#"
                else:
                    ch = "."
                row_str.append(f"  {ch}  ")
            out += " ".join(row_str) + "\n"
        print(out)
