from src.ai_project import rl


def test_env_step_and_reset():
    env = rl.ExperimentEnv(max_budget=3, seed=1)
    obs = env.reset()
    assert isinstance(obs, tuple)
    next_obs, reward, done = env.step(rl.ACTION_RUN_PILOT)
    assert isinstance(next_obs, tuple)
    assert isinstance(reward, float)


def test_qlearning_training_runs():
    agent, returns = rl.train_qlearner(episodes=10, max_budget=3)
    assert len(returns) == 10
    # Q-table should have entries
    assert isinstance(agent.Q, dict)


def test_baseline_eval():
    avg = rl.evaluate_policy(rl.baseline_policy, episodes=5, max_budget=3)
    assert isinstance(avg, float)
