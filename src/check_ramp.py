"""Measure how large the ramp penalty is next to the cost+carbon reward, for the RBC.
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
import numpy as np
from train_sb3 import make_sb3_env

def rbc_year_reward(reward, ramp_weight=1.0):
    env = make_sb3_env(reward=reward, residual=True, scale=0.1, ramp_weight=ramp_weight)
    obs, _ = env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        obs, r, term, trunc, _ = env.step(np.zeros(env.action_space.shape))
        total += r
        done = term or trunc
    return total

cost = rbc_year_reward("costcarbon")
both = rbc_year_reward("costcarbonramp", ramp_weight=1.0)
ramp = cost - both
print(f"cost+carbon term: {cost:,.0f}")
print(f"ramp penalty at weight 1.0: {ramp:,.0f}  ({ramp / abs(cost):.1%} of cost term)")