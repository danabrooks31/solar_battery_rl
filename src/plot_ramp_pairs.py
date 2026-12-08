"""Paired comparison: each ramp-penalty run vs its sweep-1 twin (same noise, scale and seed).

Points on the dashed diagonal mean "no change". Left panel: score; right panel: grid shape D.
Written with help from Claude (Anthropic); see ATTRIBUTION.md.
"""
import glob
import re

import matplotlib.pyplot as plt

PATTERN = re.compile(
    r"ppo_(?P<reward>costcarbon(?:ramp_rw(?P<w>[\d.]+))?)_std(?P<std>-?[\d.]+)_res(?P<scale>[\d.]+)_.*_seed(?P<seed>\d+)"
    r"\s+C=[\d.]+ G=[\d.]+ D=(?P<D>[\d.]+) score=(?P<score>[\d.]+)")
NO_RAMP_LOGS = "cluster/sweep1/logs/*.out"
RAMP_LOGS = ["cluster/*/logs/*.out", "logs/ramp_s0.2_w0.5_seed*.log"]  # CHANGED: search every cluster folder
SCALE_STYLE = {"0.1": ("#257de0", "o"), "0.2": ("#f47230", "s")}


def read(patterns, ramp):
    results = {}
    for pattern in patterns:
        for path in glob.glob(pattern):
            for line in open(path):
                m = PATTERN.search(line)
                if m is None:
                    continue
                is_ramp = m["w"] is not None
                if is_ramp != ramp or (ramp and m["w"] != "0.5"):
                    continue
                key = (m["std"], m["scale"], m["seed"])
                results[key] = (float(m["score"]), float(m["D"]))
    return results


def main():
    base = read([NO_RAMP_LOGS], ramp=False)
    ramp = read(RAMP_LOGS, ramp=True)
    pairs = sorted(k for k in ramp if k in base)
    print(f"{len(pairs)} paired runs")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, i, name in [(axes[0], 0, "Score (lower is better)"), (axes[1], 1, "Grid shape D (lower is better)")]:
        xs = [base[k][i] for k in pairs]
        ys = [ramp[k][i] for k in pairs]
        lo, hi = min(xs + ys) - 0.002, max(xs + ys) + 0.002
        ax.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=1, label="No change")
        for scale, (color, marker) in SCALE_STYLE.items():
            pts = [(base[k][i], ramp[k][i]) for k in pairs if k[1] == scale]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], color=color, marker=marker, s=50,
                       edgecolor="white", linewidth=1, label=f"Correction scale {scale}", zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("Without ramp penalty (sweep 1)")
        ax.set_ylabel("With ramp penalty (w = 0.5)")
        ax.set_title(name)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper left")
    fig.suptitle(f"Custom PPO: adding a ramp penalty changes nothing ({len(pairs)} paired runs, same settings and seed)")  # CHANGED
    fig.tight_layout()
    fig.savefig("docs/figures/ramp_pairs.png", dpi=150)
    print("Saved docs/figures/ramp_pairs.png")


if __name__ == "__main__":
    main()