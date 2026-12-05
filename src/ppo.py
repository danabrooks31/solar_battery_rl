"""PPO (Proximal Policy Optimization) written from scratch in PyTorch for CityLearn.

Follows Schulman et al. 2017 ("Proximal Policy Optimization Algorithms") with GAE
(Schulman et al. 2016).

AI attribution: written step by step with Claude (Anthropic) as a tutor; typed, tested
and debugged by Dana Brooks.
"""
import torch
import torch.nn as nn
from torch.distributions import Normal


def mlp(in_dim, out_dim, hidden=64):
    """A small fully connected network: 2 hidden layers with layer norm and tanh."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


class ActorCritic(nn.Module):
    """Actor: observation -> Gaussian over actions. Critic: observation -> predicted return."""

    def __init__(self, obs_dim, act_dim, log_std_init=-1.0):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim)
        self.critic = mlp(obs_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def dist(self, obs):
        mean = self.actor(obs)
        return Normal(mean, self.log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


if __name__ == "__main__":
    from train_sb3 import make_sb3_env

    env = make_sb3_env(reward="costcarbon", residual=True, scale=0.2)
    obs, _ = env.reset(seed=0)
    net = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0])
    obs_t = torch.as_tensor(obs, dtype=torch.float32)
    d = net.dist(obs_t)
    action = d.sample()
    print("obs shape:", tuple(obs_t.shape))
    print("action shape:", tuple(action.shape), "first values:", action[:3].tolist())
    print("log prob:", d.log_prob(action).sum().item())
    print("value:", net.value(obs_t).item())
    env.close()