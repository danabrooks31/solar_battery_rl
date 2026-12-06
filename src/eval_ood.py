"""Score each controller on phase 1 (training data) and phase 2 (never trained on).
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
from citylearn.citylearn import CityLearnEnv

from simulate import CONTROLLERS, run_year

for d in ["citylearn_challenge_2022_phase_1", "citylearn_challenge_2022_phase_2"]:
    names = [b.name for b in CityLearnEnv(d, central_agent=True).buildings]
    print(d, "buildings:", names)
    for c in CONTROLLERS:
        _, k = run_year(c, dataset=d)
        print(f"  {c:22s} score={k['score']:.3f}  C={k['C']:.3f} G={k['G']:.3f} D={k['D']:.3f}")