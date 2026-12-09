"""PPO (Proximal Policy Optimization) written from scratch in PyTorch for CityLearn.

Follows Schulman et al. 2017 ("Proximal Policy Optimization Algorithms") with GAE
(Schulman et al. 2016).

AI attribution: written step by step with Claude (Anthropic) as a tutor; typed, tested
and debugged by Dana Brooks.
"""
import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np

# [RUBRIC #14] Layer normalization (3 pts): nn.LayerNorm after each hidden layer keeps activations
# in a stable range, so training doesn't swing when inputs (prices, kWh, hours) have very different scales
##A small network: 47 inputs → 64 → 64 → outputs, with LayerNorm + tanh
def mlp(in_dim, out_dim, hidden=64):
    """A small fully connected network: 2 hidden layers with layer norm and tanh."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )

# [RUBRIC #1] Developed PPO from scratch (10 pts): actor-critic network, Gaussian policy
##Actor: obs → mean action, plus a learned log_std (the noise). Critic: obs → predicted return
class ActorCritic(nn.Module):
    """Actor: observation -> Gaussian over actions. Critic: observation -> predicted return."""

    def __init__(self, obs_dim, act_dim, log_std_init=-1.0):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim)  # actor: observation -> mean action
        self.critic = mlp(obs_dim, 1)  # critic: observation -> expected return
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))  # learned noise level (exploration)
        ##This makes the actor's last layer start with tiny weights, so at the very start the agent outputs about 0. Combined with the residual wrapper, that means training starts at the RBC instead of at random behavior.
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def dist(self, obs):
        mean = self.actor(obs)
        return Normal(mean, self.log_std.exp())  # Gaussian policy pi_theta(a|s)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


class RewardScaler:
    """Divide rewards by a running std of the discounted return (same idea as SB3's VecNormalize)."""

    def __init__(self, gamma=0.99):
        self.gamma = gamma
        self.ret = 0.0
        self.count = 1e-4
        self.mean = 0.0
        self.var = 1.0

    def __call__(self, reward, done):
        self.ret = self.ret * self.gamma + reward
        self.count += 1
        delta = self.ret - self.mean
        self.mean += delta / self.count
        self.var += (delta * (self.ret - self.mean) - self.var) / self.count
        if done:
            self.ret = 0.0
        return float(np.clip(reward / (np.sqrt(self.var) + 1e-8), -10, 10))  # scale rewards to about unit size

# [RUBRIC #1] Developed PPO from scratch: rollout collection with the current policy
def collect_rollout(env, net, obs, n_steps, scaler):
    """Play n_steps with the current policy and record everything PPO needs."""
    buf = {k: [] for k in ["obs", "act", "logp", "val", "rew", "done"]}
    finished = []
    for _ in range(n_steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            d = net.dist(obs_t)
            act = d.sample()  # explore: sample an action from the Gaussian
            logp = d.log_prob(act).sum()  # remember its probability for the PPO ratio
            val = net.value(obs_t)  # critic's guess, used for advantages
        env_act = np.clip(act.numpy(), env.action_space.low, env.action_space.high)
        next_obs, reward, terminated, truncated, info = env.step(env_act)
        done = terminated or truncated
        buf["obs"].append(obs_t)
        buf["act"].append(act)
        buf["logp"].append(logp)
        buf["val"].append(val)
        buf["rew"].append(scaler(float(reward), done))
        buf["done"].append(float(done))
        if done:
            finished.append(info["episode"]["r"])
            next_obs, _ = env.reset()
        obs = next_obs
    with torch.no_grad():
        last_val = net.value(torch.as_tensor(obs, dtype=torch.float32))
    batch = {k: torch.stack(buf[k]) for k in ["obs", "act", "logp", "val"]}
    batch["rew"] = torch.tensor(buf["rew"], dtype=torch.float32)
    batch["done"] = torch.tensor(buf["done"], dtype=torch.float32)
    return batch, last_val, obs, finished

# [RUBRIC #1] Developed PPO from scratch: Generalized Advantage Estimation (GAE)
##Works out each action's advantage: better or worse than the critic expected?
def compute_gae(batch, last_val, gamma=0.99, lam=0.95):
    """Generalized Advantage Estimation: how much better each action did than the critic expected."""
    rew, val, done = batch["rew"], batch["val"], batch["done"]
    n = len(rew)
    adv = torch.zeros(n)
    next_adv = 0.0
    for t in reversed(range(n)):
        next_val = last_val if t == n - 1 else val[t + 1]
        not_done = 1.0 - done[t]
        delta = rew[t] + gamma * next_val * not_done - val[t]  # TD error: r + gamma*V(next) - V(now)
        next_adv = delta + gamma * lam * not_done * next_adv  # GAE: discounted sum of TD errors
        adv[t] = next_adv
    batch["adv"] = adv
    batch["ret"] = adv + val  # targets for the critic
    return batch


# [RUBRIC #1] Developed PPO from scratch: clipped-objective update (Schulman et al. 2017)
##The clipped PPO loss, 10 epochs × minibatches of 64, Adam, gradient clipping 0.5
def ppo_update(net, optimizer, batch, epochs=10, minibatch_size=64, clip=0.2, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5):
    """PPO clipped-objective update (Schulman et al. 2017). Returns average training stats."""
    n = len(batch["rew"])
    adv = (batch["adv"] - batch["adv"].mean()) / (batch["adv"].std() + 1e-8)  # normalize advantages
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
    for _ in range(epochs):
        idx = torch.randperm(n)
        for start in range(0, n, minibatch_size):
            mb = idx[start:start + minibatch_size]
            d = net.dist(batch["obs"][mb])
            new_logp = d.log_prob(batch["act"][mb]).sum(-1)
            log_ratio = new_logp - batch["logp"][mb]
            ratio = torch.exp(log_ratio)  # new policy prob / old policy prob

            unclipped = ratio * adv[mb]
            clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * adv[mb]  # clip the ratio to [0.8, 1.2]
            policy_loss = -torch.min(unclipped, clipped).mean()  # PPO: take the more pessimistic of the two
            value_loss = ((net.value(batch["obs"][mb]) - batch["ret"][mb]) ** 2).mean()  # critic learns to predict returns
            entropy = d.entropy().sum(-1).mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            # [RUBRIC #15] Gradient clipping (3 pts): caps the gradient norm at 0.5 so one bad minibatch can't
            # make a huge update (training stability)
            nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            optimizer.step()  # Adam update

            with torch.no_grad():
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())  # how far the policy moved (should stay small)
                stats["clip_frac"].append(((ratio - 1).abs() > clip).float().mean().item())
    return {k: float(np.mean(v)) for k, v in stats.items()}


if __name__ == "__main__":
    from stable_baselines3.common.monitor import Monitor
    from train_sb3 import make_sb3_env

    torch.manual_seed(0)
    env = Monitor(make_sb3_env(reward="costcarbon", residual=True, scale=0.2))
    obs, _ = env.reset(seed=0)
    net = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0])
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    scaler = RewardScaler()
    for it in range(3):
        batch, last_val, obs, finished = collect_rollout(env, net, obs, 2048, scaler)
        batch = compute_gae(batch, last_val)
        s = ppo_update(net, optimizer, batch)
        print(f"iter {it}: " + "  ".join(f"{k}={v:.4f}" for k, v in s.items()))
    env.close()