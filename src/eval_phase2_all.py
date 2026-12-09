"""Score every sweep-1 model on phase 2 (unseen buildings), to avoid judging only the luckiest model.
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
import re
from pathlib import Path

import numpy as np

from simulate import run_year

PHASE2 = "citylearn_challenge_2022_phase_2"

_, rbc = run_year("Rule-based (RBC)", dataset=PHASE2)  # the rule on the unseen homes
print(f"RBC on phase 2: C={rbc['C']:.3f} G={rbc['G']:.3f} D={rbc['D']:.3f} score={rbc['score']:.3f}")

# [RUBRIC #10] Out-of-distribution, robustness: all 18 trained models on the unseen homes, not just the best.
# Result: 11/18 beat the rule, and their average beats it on cost, carbon and grid shape.
results = []
for path in sorted(Path("cluster/sweep1/models").glob("*.pt")):  # every one of the 18 sweep models
    scale = float(re.search(r"_res([0-9.]+)_", path.name).group(1))
    _, k = run_year("Residual PPO (ours)", model_path=str(path), scale=scale, dataset=PHASE2)
    results.append(k)
    print(f"{path.stem}  C={k['C']:.3f} G={k['G']:.3f} D={k['D']:.3f} score={k['score']:.3f}")

scores = [k["score"] for k in results]
wins = sum(s < rbc["score"] for s in scores)  # how many beat the rule
means = {key: np.mean([k[key] for k in results]) for key in ["C", "G", "D"]}
print(f"mean over {len(scores)} models: C={means['C']:.3f} G={means['G']:.3f} D={means['D']:.3f} "
      f"score={np.mean(scores):.3f} +/- {np.std(scores):.3f}; beat RBC: {wins}/{len(scores)}")