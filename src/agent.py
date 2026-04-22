# src/agent.py
import numpy as np
from dataclasses import dataclass
from .environment import BatterySchedulingEnvironment

@dataclass
class QLearningConfig:
    alpha: float = 0.1       # learning rate
    gamma: float = 0.95      # discount factor
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995
    n_actions: int = 3       # discharge, idle, charge

class QLearningAgent:
    def __init__(self, env: BatterySchedulingEnvironment, config: QLearningConfig | None = None):
        self.env = env
        self.config = config or QLearningConfig()
        self.epsilon = self.config.epsilon_start

        # State space sizes
        self.n_hours = self.env.config.episode_length
        self.n_soc = self.env.config.soc_bins
        self.n_load = 3
        self.n_price = 3
        self.n_actions = self.config.n_actions

        self.Q = np.zeros(
            (self.n_hours, self.n_soc, self.n_load, self.n_price, self.n_actions),
            dtype=float,
        )

    def select_action(self, state: np.ndarray) -> int:
        h, s, l, p = self.env.discretize_state(state)

        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        q_vals = self.Q[h, s, l, p, :]
        return int(np.argmax(q_vals))

    def update(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        h, s, l, p = self.env.discretize_state(state)
        nh, ns, nl, np_ = self.env.discretize_state(next_state)

        q_old = self.Q[h, s, l, p, action]
        if done:
            target = reward
        else:
            target = reward + self.config.gamma * np.max(self.Q[nh, ns, nl, np_, :])

        self.Q[h, s, l, p, action] = q_old + self.config.alpha * (target - q_old)

    def decay_epsilon(self):
        self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)
