"""Train our from-scratch PPO (src/ppo.py) on CityLearn and score it like train_sb3.py.

AI attribution: written step by step with Claude (Anthropic) as a tutor; typed, tested
and debugged by Dana Brooks.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor

from evaluate import score
from oracle import OracleForecastWrapper  # NEW
from ppo import ActorCritic, RewardScaler, collect_rollout, compute_gae, ppo_update
from train_sb3 import STEPS_PER_YEAR, make_sb3_env

N_STEPS = 2048


def evaluate_policy(net, residual, scale, oracle=False):  # NEW: oracle argument
    """One deterministic year (actor's mean action, no noise), scored with the challenge metrics."""
    env = make_sb3_env(residual=residual, scale=scale)
    if oracle:  # NEW
        env = OracleForecastWrapper(env)
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        with torch.no_grad():
            mean = net.actor(torch.as_tensor(obs, dtype=torch.float32))  # evaluation uses the mean action: no noise
        action = np.clip(mean.numpy(), env.action_space.low, env.action_space.high)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    result = score(env.unwrapped.evaluate())
    env.close()
    return result


def explained_variance(values, returns):
    """1 = critic predicts returns perfectly, 0 = no better than guessing the average."""
    var = returns.var()
    return float(1 - (returns - values).var() / var) if var > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-std-init", type=float, default=-1.0)
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-decay", action="store_true")
    parser.add_argument("--reward", choices=["costcarbon", "costcarbonramp"], default="costcarbon")
    parser.add_argument("--ramp-weight", type=float, default=0.5)
    parser.add_argument("--oracle", action="store_true")  # NEW
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    res_tag = f"_res{args.scale}" if args.residual else ""
    decay_tag = "_decay" if args.lr_decay else ""
    rw_tag = f"_rw{args.ramp_weight}" if args.reward == "costcarbonramp" else ""
    oracle_tag = "_oracle" if args.oracle else ""  # NEW
    run_name = f"ppo_{args.reward}{rw_tag}{oracle_tag}_std{args.log_std_init}{res_tag}_lr{args.lr}{decay_tag}_ep{args.episodes}_seed{args.seed}"
    Path(f"runs/{run_name}").mkdir(parents=True, exist_ok=True)

    env = make_sb3_env(reward=args.reward, residual=args.residual, scale=args.scale, ramp_weight=args.ramp_weight)
    if args.oracle:  # NEW
        env = OracleForecastWrapper(env)
    env = Monitor(env)
    obs, _ = env.reset(seed=args.seed)
    net = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0], args.log_std_init)  # 47 observations in, 5 battery actions out
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)  # Adam optimizer
    scaler = RewardScaler()


    n_iters = int(np.ceil(args.episodes * STEPS_PER_YEAR / N_STEPS))  # number of 2,048-hour updates
    ep_returns = []
    with open(f"runs/{run_name}/progress.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time/total_timesteps", "rollout/ep_rew_mean", "train/explained_variance", "train/approx_kl", "train/clip_frac", "train/std"])
        # [RUBRIC #1] Developed PPO from scratch: training loop (rollout -> GAE -> clipped update)
        for it in range(n_iters):
            # [RUBRIC #13] Learning-rate scheduling (3 pts): linear decay from lr to 0 over training (--lr-decay).
            # With less exploration noise it took the score from 0.904 to 0.881 (docs/figures/noise_decay.png)
            if args.lr_decay:
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * (1 - it / n_iters)  # learning rate shrinks linearly to 0
            batch, last_val, obs, finished = collect_rollout(env, net, obs, N_STEPS, scaler)  # 1. play 2,048 hours with the current policy
            ep_returns.extend(finished)
            batch = compute_gae(batch, last_val)  # 2. work out advantages
            ev = explained_variance(batch["val"], batch["ret"])
            s = ppo_update(net, optimizer, batch)  # 3. clipped PPO update
            steps = (it + 1) * N_STEPS
            ep_mean = float(np.mean(ep_returns[-5:])) if ep_returns else ""
            std = net.log_std.exp().mean().item()
            writer.writerow([steps, ep_mean, ev, s["approx_kl"], s["clip_frac"], std])
            f.flush()
            if finished:
                print(f"year {len(ep_returns):>3}  ep_rew_mean={ep_mean:,.0f}  expl_var={ev:.2f}  " f"kl={s['approx_kl']:.4f}  clip={s['clip_frac']:.2f}  std={std:.3f}")
    env.close()

    torch.save(net.state_dict(), f"models/{run_name}.pt")  # save the trained model
    r = evaluate_policy(net, args.residual, args.scale, args.oracle)  # NEW: pass oracle
    print(f"{run_name}  C={r['C']:.3f} G={r['G']:.3f} D={r['D']:.3f} score={r['score']:.3f}")


if __name__ == "__main__":
    main()