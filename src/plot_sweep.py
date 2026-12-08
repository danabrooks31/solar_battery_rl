"""Plot cluster sweep 1: score of every run, grouped by setting, one marker per seed.

Reads the final result line of each Slurm log (cluster/sweep1/logs/*.out), so the figure
is rebuilt from the raw outputs rather than typed-in numbers.

AI attribution: written with Claude (Anthropic); see ATTRIBUTION.md.
"""
import argparse
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt

RESULT = re.compile(r"std(?P<std>-?[\d.]+)_res(?P<scale>[\d.]+)_.*_seed(?P<seed>\d+)\s+C=.*score=(?P<score>[\d.]+)")
SEED_STYLE = {0: ("#257de0", "o"), 1: ("#f47230", "s"), 2: ("#00b894", "^")}  # color + shape per seed


def load_runs(log_dir):
    runs = []
    for path in sorted(Path(log_dir).glob("*.out")):
        for line in path.read_text().splitlines():
            m = RESULT.search(line)
            if m:
                runs.append({"std": float(m["std"]), "scale": float(m["scale"]),
                             "seed": int(m["seed"]), "score": float(m["score"])})
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", default="cluster/sweep1/logs")
    parser.add_argument("--rbc", type=float, default=0.877)
    parser.add_argument("--out", default="docs/figures/sweep1_scores.png")
    args = parser.parse_args()

    runs = load_runs(args.logs)
    settings = sorted({(r["scale"], r["std"]) for r in runs}, key=lambda s: (s[0], -s[1]))
    print(f"Found {len(runs)} runs in {len(settings)} settings")

    fig, ax = plt.subplots(figsize=(9, 5))
    for x, (scale, std) in enumerate(settings):
        group = [r for r in runs if r["scale"] == scale and r["std"] == std]
        mean = sum(r["score"] for r in group) / len(group)
        ax.hlines(mean, x - 0.25, x + 0.25, color="#191919", linewidth=2,
                  label="Mean of 3 seeds" if x == 0 else None)
        for r in group:
            color, marker = SEED_STYLE[r["seed"]]
            offset = (r["seed"] - 1) * 0.08
            ax.scatter(x + offset, r["score"], color=color, marker=marker, s=60,
                       edgecolor="white", linewidth=1, zorder=3,
                       label=f"Seed {r['seed']}" if x == 0 else None)

    best = min(runs, key=lambda r: r["score"])
    bx = settings.index((best["scale"], best["std"])) + (best["seed"] - 1) * 0.08
    ax.annotate(f"final model ({best['score']:.3f})", xy=(bx, best["score"]),
                xytext=(bx - 1.6, best["score"] + 0.0005), color="#191919",
                arrowprops=dict(arrowstyle="-", color="#666666", linewidth=1))

    ax.axhline(args.rbc, linestyle="--", color="#666666", linewidth=1.5,
               label=f"Rule-based controller ({args.rbc:.3f})")
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([f"{math.exp(std):.3f}" for scale, std in settings])
    ax.set_xlabel("Exploration noise (starting std of the action distribution)")
    scales = sorted({scale for scale, std in settings})
    for k, scale in enumerate(scales):
        cols = [i for i, (sc, _) in enumerate(settings) if sc == scale]
        ax.text(sum(cols) / len(cols), 1.0, f"Correction scale {scale}", ha="center", va="bottom",
                transform=ax.get_xaxis_transform(), color="#191919", fontweight="bold")
        if k > 0:
            ax.axvline(cols[0] - 0.5, color="#cccccc", linewidth=1)
    ax.set_ylabel("Score (C+G)/2, lower is better")
    ax.set_title("Custom PPO, sweep 1: the seed moves the score more than the settings", pad=28)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()