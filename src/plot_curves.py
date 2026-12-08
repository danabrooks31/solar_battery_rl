"""Plot PPO learning curves (mean episode reward vs. training years) from SB3-format CSV logs.

Written with help from Claude (Anthropic); see ATTRIBUTION.md.
"""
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
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--max-years", type=float, default=None)
    parser.add_argument("--title", default=None)  # NEW
    args = parser.parse_args()

    if args.labels is not None and len(args.labels) != len(args.runs):
        parser.error(f"got {len(args.runs)} runs but {len(args.labels)} labels")
    labels = args.labels or [Path(r).name for r in args.runs]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for run_dir, label in zip(args.runs, labels):
        df = pd.read_csv(Path(run_dir) / "progress.csv")
        df = df.dropna(subset=["rollout/ep_rew_mean"])
        years = df["time/total_timesteps"] / STEPS_PER_YEAR
        if args.max_years is not None:
            keep = years <= args.max_years
            df, years = df[keep], years[keep]
        ax.plot(years, df["rollout/ep_rew_mean"], label=label)

    if args.ref is not None:
        ax.axhline(args.ref, linestyle="--", color="gray", label="Rule-based controller (no learning)")
    if args.title is not None:  # NEW
        ax.set_title(args.title)  # NEW
    ax.set_xlabel("Training years (episodes)")
    ax.set_ylabel("Mean episode reward (higher is better)")
    ax.legend()
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()