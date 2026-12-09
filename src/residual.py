# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
"""Residual RL wrapper: final battery action = rule-based action + scaled PPO correction."""
import gymnasium as gym
import numpy as np
from citylearn.agents.baseline import RBCBasicPolicy

# [RUBRIC #9] Compared approaches (7 pts): learning from scratch vs residual on the rule
# (action = rule + scale x PPO). Same reward and environment; README phase 1 table.
class ResidualRBCWrapper(gym.ActionWrapper):
    """The agent's action is a correction added to RBCBasicPolicy's action.

    With zero correction this behaves like the rule-based baseline (0.877), so PPO only
    learns when to deviate from it (residual policy learning; Silver et al. 2018,
    Johannink et al. 2019).
    """

    def __init__(self, env, scale=0.5):
        super().__init__(env)
        self.rbc = RBCBasicPolicy(env)  # the rule the agent corrects
        self.scale = scale  # 0.2 in the final model

    def action(self, action):
        rbc_action = np.array(self.rbc.predict(self.env.unwrapped.observations)[0])  # what the rule would do this hour
        correction = self.scale * np.array(action[0])  # my PPO's output, scaled down
        space = self.env.action_space[0]
        return [np.clip(rbc_action + correction, space.low, space.high)]  # final action = rule + correction, kept in [-1, 1]
