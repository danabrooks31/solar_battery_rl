"""Plot PPO learning curves (mean episode reward vs. training years) from SB3 CSV logs."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STEPS_PER_YEAR = 8759


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default="docs/figures/learning_curves.png")
    parser.add_argument("--ref", type=float, default=None)
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for run_dir in args.runs:
        df = pd.read_csv(Path(run_dir) / "progress.csv")
        df = df.dropna(subset=["rollout/ep_rew_mean"])
        years = df["time/total_timesteps"] / STEPS_PER_YEAR
        ax.plot(years, df["rollout/ep_rew_mean"], label=Path(run_dir).name)

    ax.set_xlabel("Training years (episodes)")
    if args.ref is not None:
        ax.axhline(args.ref, linestyle="--", color="gray", label="RBC (no learning)")
    ax.set_ylabel("Mean episode reward (higher is better)")
    ax.legend()
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()