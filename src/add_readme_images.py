"""Insert the experiment and error-analysis charts into README.md (two side-by-side rows each spot).
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
TAG = "<" + "img"  # built in two pieces so chat tools don't treat it as an image

def pair(a, alt_a, b, alt_b):
    return (f'<p>\n  {TAG} src="docs/figures/{a}" width="49%" alt="{alt_a}">\n'
            f'  {TAG} src="docs/figures/{b}" width="49%" alt="{alt_b}">\n</p>\n\n')

experiments = (pair("std_ablation.png", "SB3 PPO learning from scratch",
                    "noise_decay.png", "Custom PPO: less noise and learning-rate decay")
               + pair("sweep1_scores.png", "18-run sweep: score by setting and seed",
                      "ramp_pairs.png", "Ramp penalty: 18 paired runs"))
errors = pair("saving_by_hour.png", "Cost saving vs the RBC by hour of day",
              "battery_cycle.png", "Average battery charge by hour: RBC vs agent")

text = open("README.md").read()
if TAG in text:
    print("Charts already in README.md; nothing changed.")
else:
    text = text.replace("**Why each result came out the way it did**",
                        experiments + "**Why each result came out the way it did**", 1)
    text = text.replace("**Forecaster** (standalone", errors + "**Forecaster** (standalone", 1)
    open("README.md", "w").write(text)
    print("Added", text.count(TAG), "charts.")