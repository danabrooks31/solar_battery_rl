"""Score every sweep-1 model on phase 2 (unseen buildings), to avoid judging only the luckiest model.
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
import re
from pathlib import Path

import numpy as np

from simulate import run_year

PHASE2 = "citylearn_challenge_2022_phase_2"

_, rbc = run_year("Rule-based (RBC)", dataset=PHASE2)
print(f"RBC on phase 2: {rbc['score']:.3f}")

scores = []
for path in sorted(Path("cluster/sweep1/models").glob("*.pt")):
    scale = float(re.search(r"_res([0-9.]+)_", path.name).group(1))
    _, k = run_year("Residual PPO (ours)", model_path=str(path), scale=scale, dataset=PHASE2)
    scores.append(k["score"])
    print(f"{path.stem}  score={k['score']:.3f}")

wins = sum(s < rbc["score"] for s in scores)
print(f"mean over {len(scores)} models: {np.mean(scores):.3f} +/- {np.std(scores):.3f}; beat RBC: {wins}/{len(scores)}")