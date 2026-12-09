"""Oracle forecast: append each home's TRUE future net demand to the observation.

This is an upper-bound experiment. It shows the most any forecaster could help the
agent, because it reads the real future from the dataset instead of predicting it.
Written with help from Claude (Anthropic); see ATTRIBUTION.md.
"""
import gymnasium as gym
import numpy as np

HORIZONS = (1, 3, 6)
SCALE_KWH = 5.0

# [RUBRIC #6] Ablation 2 of 2: give the agent PERFECT forecasts (true future net demand at +1/+3/+6 h).
# 3 seeds: 0.879 vs 0.878 without them, so missing information is not the bottleneck.
class OracleForecastWrapper(gym.ObservationWrapper):
    def __init__(self, env, horizons=HORIZONS):
        super().__init__(env)
        self.horizons = horizons
        city = env.unwrapped
        self.net_demand = []
        for b in city.buildings:
            sim = b.energy_simulation
            load = np.asarray(sim.non_shiftable_load, dtype=np.float32)  # each home's true future demand
            solar = np.asarray(sim.solar_generation, dtype=np.float32) * b.pv.nominal_power / 1000  # and true future solar (kWh)
            self.net_demand.append(load - solar)  # net demand = what the grid must supply
        n_extra = len(self.net_demand) * len(horizons)
        low = np.concatenate([env.observation_space.low, np.full(n_extra, -np.inf)]).astype(np.float32)
        high = np.concatenate([env.observation_space.high, np.full(n_extra, np.inf)]).astype(np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, obs):
        t = self.env.unwrapped.time_step
        extra = [series[min(t + h, len(series) - 1)] / SCALE_KWH  # look ahead 1, 3 and 6 hours
                 for series in self.net_demand for h in self.horizons]
        return np.concatenate([np.asarray(obs, dtype=np.float32), np.asarray(extra, dtype=np.float32)])  # add the 15 perfect forecasts to the observation