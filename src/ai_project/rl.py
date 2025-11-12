"""
RL module: implement a small MDP for iterative experiment strategy and a Q-learning agent.

State representation (discrete for simplicity):
- posterior_binned: 0..4 (posterior ranges)
- budget: 0..max_budget

Actions:
- 0: run_pilot (low cost, moderate info)
- 1: collect_data (higher cost, higher info)
- 2: tune (low cost, small info)
- 3: stop

Reward: information gain (delta posterior) - cost_penalty

This is a deterministic small simulator to compare learned Q-learning policy vs a fixed baseline.
"""

from typing import Tuple, Dict, List
import random
import math


ACTION_RUN_PILOT = 0
ACTION_COLLECT_DATA = 1
ACTION_TUNE = 2
ACTION_STOP = 3
ACTION_NAMES = {0: "run_pilot", 1: "collect_data", 2: "tune", 3: "stop"}


class ExperimentEnv:
    def __init__(self, max_budget: int = 5, seed: int = 0):
        self.max_budget = max_budget
        self.seed = seed
        random.seed(seed)

    def reset(self) -> Tuple[int, int, float]:
        self.posterior = 0.2
        self.budget = self.max_budget
        return self._obs()

    def _obs(self) -> Tuple[int, int, float]:
        # return discretized posterior, budget, and continuous posterior
        bin_idx = self._posterior_bin(self.posterior)
        return (bin_idx, self.budget, self.posterior)

    def _posterior_bin(self, p: float) -> int:
        # 5 bins: [0,0.2), [0.2,0.4), ... [0.8,1.0]
        return min(4, int(p * 5))

    def step(self, action: int) -> Tuple[Tuple[int, int, float], float, bool]:
        # returns (obs, reward, done)
        if action == ACTION_RUN_PILOT:
            delta = random.uniform(0.0, 0.3)
            cost = 1
        elif action == ACTION_COLLECT_DATA:
            delta = random.uniform(0.05, 0.25)
            cost = 2
        elif action == ACTION_TUNE:
            delta = random.uniform(-0.05, 0.15)
            cost = 1
        else:  # stop
            delta = 0.0
            cost = 0

        old_p = self.posterior
        self.posterior = min(0.999, max(0.001, self.posterior + delta))
        self.budget -= cost
        info_gain = abs(self.posterior - old_p)
        reward = info_gain - 0.1 * cost
        done = self.budget <= 0 or action == ACTION_STOP
        return (self._obs(), reward, done)


class QLearner:
    def __init__(self, alpha: float = 0.5, gamma: float = 0.9, epsilon: float = 0.1):
        # state is (posterior_bin, budget)
        self.Q: Dict[Tuple[int, int], List[float]] = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def _get_Q(self, state: Tuple[int, int]) -> List[float]:
        if state not in self.Q:
            self.Q[state] = [0.0 for _ in range(4)]
        return self.Q[state]

    def act(self, state: Tuple[int, int], greedy: bool = False) -> int:
        q = self._get_Q(state)
        if not greedy and random.random() < self.epsilon:
            return random.randrange(4)
        return int(max(range(4), key=lambda a: q[a]))

    def update(self, state: Tuple[int, int], action: int, reward: float, next_state: Tuple[int, int], done: bool):
        q = self._get_Q(state)
        q_next = self._get_Q(next_state)
        target = reward if done else reward + self.gamma * max(q_next)
        q[action] += self.alpha * (target - q[action])


def train_qlearner(episodes: int = 200, max_budget: int = 5) -> Tuple[QLearner, List[float]]:
    env = ExperimentEnv(max_budget=max_budget)
    agent = QLearner()
    returns = []
    for ep in range(episodes):
        obs = env.reset()
        state = (obs[0], obs[1])
        total = 0.0
        for t in range(100):
            action = agent.act(state)
            (next_obs, reward, done) = env.step(action)
            next_state = (next_obs[0], next_obs[1])
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total += reward
            if done:
                break
        returns.append(total)
    return agent, returns


def baseline_policy(state: Tuple[int, int]) -> int:
    # simple baseline: run pilot until budget < 2 then stop
    posterior_bin, budget = state
    if budget >= 2:
        return ACTION_RUN_PILOT
    else:
        return ACTION_STOP


def evaluate_policy(policy_func, episodes: int = 50, max_budget: int = 5) -> float:
    env = ExperimentEnv(max_budget=max_budget)
    total_returns = 0.0
    for _ in range(episodes):
        obs = env.reset()
        state = (obs[0], obs[1])
        total = 0.0
        for _ in range(100):
            action = policy_func(state)
            (next_obs, reward, done) = env.step(action)
            state = (next_obs[0], next_obs[1])
            total += reward
            if done:
                break
        total_returns += total
    return total_returns / episodes


if __name__ == "__main__":
    print("Training Q-learner...")
    agent, returns = train_qlearner(episodes=200)
    print("Average return (last 10 episodes):", sum(returns[-10:]) / 10)
    print("Baseline evaluation:", evaluate_policy(baseline_policy))
