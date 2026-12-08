# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
"""Check: residual wrapper with zero correction should reproduce the RBC baseline (~0.877)."""

import numpy as np
from evaluate import score
from train_sb3 import make_sb3_env

env = make_sb3_env(residual=True)
obs, _ = env.reset(seed=0)
zero = np.zeros(env.action_space.shape)
done = False
while not done:
    obs, reward, terminated, truncated, _ = env.step(zero)
    done = terminated or truncated
print(score(env.unwrapped.evaluate()))
env.close()