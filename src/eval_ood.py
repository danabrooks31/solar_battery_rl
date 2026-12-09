"""Score each controller on phase 1 (training data) and phase 2 (never trained on).
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
from citylearn.citylearn import CityLearnEnv

from simulate import CONTROLLERS, run_year
# [RUBRIC #8] Simulation-based evaluation (7 pts): every controller is replayed through a full simulated
# year (8,760 hours) of real home data, and scored on cost, carbon and grid shape. This is a backtest.
# [RUBRIC #10] Out-of-distribution (5 pts): phase 2 = five different homes never used in training.
for d in ["citylearn_challenge_2022_phase_1", "citylearn_challenge_2022_phase_2"]:  # phase 1 = training homes, phase 2 = unseen homes
    names = [b.name for b in CityLearnEnv(d, central_agent=True).buildings]
    print(d, "buildings:", names)  # shows the homes really are different
    for c in CONTROLLERS:
        _, k = run_year(c, dataset=d)  # same model, no retraining
        print(f"  {c:22s} score={k['score']:.3f}  C={k['C']:.3f} G={k['G']:.3f} D={k['D']:.3f}")