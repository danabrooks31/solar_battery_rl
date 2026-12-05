"""Score a custom PPO model with zero, mean, and sampled actions.
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
import numpy as np
import torch
from evaluate import score
from ppo import ActorCritic
from train_sb3 import make_sb3_env

MODEL = "models/ppo_costcarbon_std-1.0_res0.2_lr0.0001_ep50_seed0.pt"

def run_year(net, mode, seed=0):
    env = make_sb3_env(reward="costcarbon", residual=True, scale=0.2)
    obs, _ = env.reset(seed=seed)
    torch.manual_seed(seed)
    low, high = env.action_space.low, env.action_space.high
    total, done = 0.0, False
    while not done:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32)
            if mode == "zero":
                act = torch.zeros(len(low))
            elif mode == "mean":
                act = net.actor(o)
            else:
                act = net.dist(o).sample()
        obs, r, term, trunc, _ = env.step(np.clip(act.numpy(), low, high))
        total += r
        done = term or trunc
    return total, score(env.unwrapped.evaluate())["score"]

if __name__ == "__main__":
    env = make_sb3_env(reward="costcarbon", residual=True, scale=0.2)
    net = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0])
    net.load_state_dict(torch.load(MODEL))
    net.eval()
    for mode in ["zero", "mean", "sample"]:
        r, s = run_year(net, mode)
        print(f"{mode:6s}  reward={r:,.0f}  score={s:.3f}")