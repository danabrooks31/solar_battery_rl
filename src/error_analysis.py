"""Error analysis: when does the PPO agent save (or lose) money compared with the rule-based controller?
Saves plots to docs/figures/.
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from simulate import run_year

OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

rbc, _ = run_year("Rule-based (RBC)")
ppo, _ = run_year("Residual PPO (ours)")


def hourly_cost(df):
    return np.clip(df["grid_kwh"], 0, None) * df["price"]


df = rbc[["hour", "month"]].copy()
df["saving"] = hourly_cost(rbc) - hourly_cost(ppo)

print(f"RBC cost:  ${hourly_cost(rbc).sum():,.0f}")
print(f"PPO cost:  ${hourly_cost(ppo).sum():,.0f}")
print(f"Saving:    ${df['saving'].sum():,.0f}")
print(f"PPO cheaper in {(df['saving'] > 0).mean():.0%} of hours, more expensive in {(df['saving'] < 0).mean():.0%}")


def bar_plot(series, xlabel, title, filename):
    colors = ["tab:green" if v > 0 else "tab:red" for v in series]
    plt.figure(figsize=(8, 4))
    plt.bar(series.index, series.values, color=colors)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel(xlabel)
    plt.ylabel("Saving vs RBC ($), green = PPO cheaper")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=150)
    plt.close()


bar_plot(df.groupby("hour")["saving"].sum(), "Hour of day",
         "Where in the day the agent saves money vs the RBC", "saving_by_hour.png")
bar_plot(df.groupby("month")["saving"].sum(), "Month",
         "Where in the year the agent saves money vs the RBC", "saving_by_month.png")

plt.figure(figsize=(8, 4))
for name, data in [("Rule-based (RBC)", rbc), ("Residual PPO (ours)", ppo)]:
    charge = data.filter(like="battery").mean(axis=1).groupby(data["hour"]).mean()
    plt.plot(charge.index, charge.values, marker="o", label=name)
plt.xlabel("Hour of day")
plt.ylabel("Average battery charge (0-1)")
plt.title("Average daily battery cycle")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "battery_cycle.png", dpi=150)
plt.close()
print(f"Saved 3 plots to {OUT}/")