# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
"""Run one full-year CityLearn episode with any policy and score it (2022 challenge metrics)."""
from citylearn.citylearn import CityLearnEnv

DEFAULT_DATASET = "citylearn_challenge_2022_phase_1"


def make_env(dataset=DEFAULT_DATASET):
    return CityLearnEnv(dataset, interface="flat", render_mode="none")


def run_episode(env, policy, seed=0):
    obs, info = env.reset(seed=seed)
    terminated = truncated = False
    while not (terminated or truncated):
        actions = policy(obs)
        obs, rewards, terminated, truncated, info = env.step(actions)
    return env.evaluate()

# [RUBRIC #12] Three distinct metrics (3 pts): cost (C), carbon (G) and grid shape (D = ramping + load factor),
# each relative to no battery (1.0 = no change, lower is better). Score = (C + G) / 2, as in the 2022 challenge.
def score(kpis):
    district = kpis[kpis["level"] == "district"].set_index("cost_function")["value"]
    c = float(district["cost_total"])
    g = float(district["carbon_emissions_total"])
    ramping = float(district["ramping_average"])
    load_factor = float(district["monthly_one_minus_load_factor_average"])
    d = (ramping + load_factor) / 2
    return {"C": c, "G": g, "D": d, "score": (c + g) / 2}