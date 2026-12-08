# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
"""Sanity check: show CityLearn's default reward and the do-nothing episode reward"""
import inspect
import numpy as np
from citylearn.citylearn import CityLearnEnv
from citylearn.reward_function import RewardFunction
from evaluate import DEFAULT_DATASET

print(inspect.getsource(RewardFunction.calculate))

env = CityLearnEnv(DEFAULT_DATASET, central_agent=True)
obs, _ = env.reset(seed=0)
zero_action = [np.zeros(env.action_space[0].shape)]
total, done = 0.0, False
while not done:
    obs, rewards, terminated, truncated, _ = env.step(zero_action)
    total += sum(rewards)
    done = terminated or truncated
print(f"Do-nothing episode reward: {total:,.0f}")
env.close()