"""Error analysis: when does the PPO agent save (or lose) money and carbon compared with the rule-based controller?
Saves plots to docs/figures/.
AI attribution: written with Claude (Anthropic) as a tutor; See ATTRIBUTION.md."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from simulate import run_year

OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

rbc, _ = run_year("Rule-based (RBC)")
ppo, _ = run_year("Residual PPO (ours)")

# [RUBRIC #7] Error analysis (7 pts): hour-by-hour cost and carbon of my agent vs the rule.
# Where it fails: it loses money 9 am-5 pm, because it refills the batteries, partly from the grid.
# Hardest cases: January (smallest saving), and winter carbon is slightly WORSE, because buying
# shifts from night (cleanest grid) to midday. Plots: saving_by_hour/month.png, carbon_by_hour/month.png

def hourly_cost(df):
    return np.clip(df["grid_kwh"], 0, None) * df["price"]


def hourly_carbon(df):
    return np.clip(df["grid_kwh"], 0, None) * df["carbon"]


df = rbc[["hour", "month"]].copy()
df["saving"] = hourly_cost(rbc) - hourly_cost(ppo)
df["carbon_saving"] = hourly_carbon(rbc) - hourly_carbon(ppo)

print(f"RBC cost:  ${hourly_cost(rbc).sum():,.0f}")
print(f"PPO cost:  ${hourly_cost(ppo).sum():,.0f}")
print(f"Saving:    ${df['saving'].sum():,.0f}")
print(f"PPO cheaper in {(df['saving'] > 0).mean():.0%} of hours, more expensive in {(df['saving'] < 0).mean():.0%}")
print(f"RBC carbon: {hourly_carbon(rbc).sum():,.0f} kg CO2")
print(f"PPO carbon: {hourly_carbon(ppo).sum():,.0f} kg CO2")
print(f"Carbon saved: {df['carbon_saving'].sum():,.0f} kg CO2")
print(f"PPO cleaner in {(df['carbon_saving'] > 0).mean():.0%} of hours, dirtier in {(df['carbon_saving'] < 0).mean():.0%}")


def bar_plot(series, xlabel, ylabel, title, filename):
    colors = ["tab:green" if v > 0 else "tab:red" for v in series]
    plt.figure(figsize=(8, 4))
    plt.bar(series.index, series.values, color=colors)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=150)
    plt.close()


MONEY = "Saving vs RBC ($), green = PPO cheaper"
CO2 = "CO2 saved vs RBC (kg), green = PPO cleaner"
bar_plot(df.groupby("hour")["saving"].sum(), "Hour of day", MONEY,
         "Custom PPO: where in the day it saves money vs the RBC", "saving_by_hour.png")
bar_plot(df.groupby("month")["saving"].sum(), "Month", MONEY,
         "Custom PPO: where in the year it saves money vs the RBC", "saving_by_month.png")
bar_plot(df.groupby("hour")["carbon_saving"].sum(), "Hour of day", CO2,
         "Custom PPO: where in the day it saves carbon vs the RBC", "carbon_by_hour.png")
bar_plot(df.groupby("month")["carbon_saving"].sum(), "Month", CO2,
         "Custom PPO: where in the year it saves carbon vs the RBC", "carbon_by_month.png")

plt.figure(figsize=(8, 4))
for name, data in [("Rule-based (RBC)", rbc), ("Residual PPO (ours)", ppo)]:
    charge = data.filter(like="battery").mean(axis=1).groupby(data["hour"]).mean()
    plt.plot(charge.index, charge.values, marker="o", label=name)
plt.xlabel("Hour of day")
plt.ylabel("Average battery charge (0-1)")
plt.title("Custom PPO vs the RBC: average daily battery cycle")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "battery_cycle.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 4))
carbon_by_hour = rbc["carbon"].groupby(rbc["hour"]).mean()
plt.plot(carbon_by_hour.index, carbon_by_hour.values, marker="o", color="tab:gray")
plt.xlabel("Hour of day")
plt.ylabel("Grid carbon intensity (kg CO2 / kWh)")
plt.title("How clean the grid is at each hour (yearly average)")
plt.tight_layout()
plt.savefig(OUT / "carbon_intensity_by_hour.png", dpi=150)
plt.close()
print(f"Saved 6 plots to {OUT}/")