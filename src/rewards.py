"""Custon reward functions for CityLearn"""

from citylearn.reward_function import RewardFunction

class CostCarbonReward(RewardFunction):
    """Reward = - (cost + carbon) of electricity bought from the grid this hour.

    Price and carbon are each divided by their yearly average so they count about
    equally, the same way the challenge score averages C and G.
    """

    def __init__(self, env_metadata, mean_price, mean_carbon, **kwargs):
        super().__init__(env_metadata, **kwargs)
        self.mean_price = mean_price
        self.mean_carbon = mean_carbon

    def calculate(self, observations):
        reward_list = []
        for o in observations:
            grid_import = max(o["net_electricity_consumption"], 0)
            price = o["electricity_pricing"] / self.mean_price
            carbon = o["carbon_intensity"] / self.mean_carbon
            reward_list.append(-grid_import * (price + carbon))
        if self.central_agent:
            return [sum(reward_list)]
        return reward_list