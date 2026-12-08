"""Insert the experiment and error-analysis charts, each with a caption, into README.md.
Safe to run again: it first removes any charts it added before.
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
import re

TAG = "<" + "img"  # built in two pieces so chat tools don't treat it as an image


def figure(n, filename, alt, caption):
    """One centered chart at 75% width, then its caption as a normal paragraph."""
    return (f'<p align="center">\n  {TAG} src="docs/figures/{filename}" width="75%" alt="{alt}">\n</p>\n\n'
            f"*Figure {n}. {caption}*\n\n")


EXPERIMENTS = (
    figure(1, "std_ablation.png", "SB3 PPO learning from scratch",
           "Stable-Baselines3 PPO controlling the batteries with no rule-based help, two starting noise levels. "
           "The y-axis is the training reward (minus the year's electricity cost + carbon, higher is better). "
           "Both curves rise for 100 simulated years, but they end near -65,000, far below the rule-based "
           "controller's -54,098 on the same reward. Most of the rise comes from the exploration noise shrinking, "
           "not from better decisions: scored without noise, both runs land at 0.99-1.00, the same as no control. "
           "This is why the final agent only learns a correction on top of the rule-based controller.")
    + figure(2, "noise_decay.png", "Custom PPO: less noise and learning-rate decay",
             "My PPO with the residual design, same reward as Figure 1. The dashed line is the rule-based controller. "
             "P2 (blue) explores with more noise and stays about 3,000 below the line, because the random noise "
             "itself costs money. P3 (orange) starts with less noise and decays the learning rate to 0, so it trains "
             "close to the line and scores 0.881 vs P2's 0.904. P4 (green) is P3 run for 150 years: it peaks around "
             "year 107, then drifts down, and scores worse (0.886). So the final recipe uses low noise, decay, and 50 years.")
    + figure(3, "sweep1_scores.png", "18-run sweep: score by setting and seed",
             "All 18 sweep runs scored on a full year (lower is better). Left half: correction scale 0.1; right half: 0.2. "
             "Within each half, noise goes from more (0.135) to less (0.050). Each marker is one random seed, black bars "
             "are the mean of 3 seeds, and the dashed line is the rule-based controller (0.877). The black bars barely "
             "move (0.878-0.880), but the seeds spread widely: seed 1 (orange squares) beats the rule-based controller in "
             "5 of 6 settings, seed 0 (blue) never does. The seed matters more than the settings. The best run (0.872) "
             "is the final model.")
    + figure(4, "ramp_pairs.png", "Ramp penalty: 18 paired runs",
             "Each point is one setting and seed trained twice: without the ramp penalty (x-axis) and with it (y-axis). "
             "Points on the dashed diagonal mean no change. Left: score; every point is within 0.003 of the diagonal. "
             "Right: grid shape D; points sit slightly below the diagonal (about 0.001 better on average), too small "
             "to matter. The penalty targets ramps the rule-based controller creates by following the sun, and the "
             "agent's small correction cannot reshape them.")
)

ERRORS = (
    figure(5, "saving_by_hour.png", "Cost saving vs the RBC by hour of day",
           "Money the agent saves compared with the rule-based controller, added up over the whole year for each hour "
           "of the day (green = agent cheaper, red = agent more expensive). The agent loses a little from 9 am to 5 pm, "
           "when it refills the batteries more (sometimes from the grid), and wins at night and in the evening, "
           "especially at 8 pm when prices are high. Net result: about $60 a year cheaper ($6,731 vs $6,791).")
    + figure(6, "battery_cycle.png", "Average battery charge by hour: RBC vs agent",
             "Average battery charge (0 = empty, 1 = full) across the 5 homes for each hour of the day, over the year. "
             "Both follow the sun: charge in late morning, peak mid-afternoon, empty out overnight. The agent's line "
             "(orange) is lower at every hour, down to about 15% before sunrise vs about 22% for the rule-based "
             "controller. That means the agent uses stored energy the rule-based controller leaves sitting unused, "
             "which is where the night and evening savings in Figure 5 come from.")
)

text = open("README.md").read()

# Remove charts from an earlier run of this script (old side-by-side version or this one).
OLD = r'<p( align="center")?>\n(  ' + TAG + r'[^\n]*\n)+</p>\n\n(\*Figure \d+\.[^\n]*\*\n\n)?'
text = re.sub(OLD, "", text)

text = text.replace("**Why each result came out the way it did**",
                    EXPERIMENTS + "**Why each result came out the way it did**", 1)
text = text.replace("**Forecaster** (standalone", ERRORS + "**Forecaster** (standalone", 1)
open("README.md", "w").write(text)
print("Charts in README:", text.count(TAG), "| captions:", text.count("*Figure "))