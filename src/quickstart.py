# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
from citylearn.agents.baseline import RBCBasicPolicy
from citylearn.citylearn import CityLearnEnv

env = CityLearnEnv("citylearn_challenge_2022_phase_1", interface="flat", render_mode="none")
agent = RBCBasicPolicy(env)
observations, info = env.reset(seed=0)
terminated = False
truncated = False
steps = 0
while not (terminated or truncated):
    actions = agent.predict(observations)
    observations, rewards, terminated, truncated, info = env.step(actions)
    steps += 1
print("steps:", steps)
print(env.scorecard(level="district").to_string())
env.close()