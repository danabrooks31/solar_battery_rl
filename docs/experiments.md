# Experiment log

All runs: CityLearn 3.9.3, citylearn_challenge_2022_phase_1, central agent (5 batteries),
SB3 PPO defaults unless noted, eval = 1 deterministic year, seed 0.
Score = (C + G) / 2, normalized to no-control = 1.0, lower is better.
Targets: no-control 1.000, rule-based (RBC) 0.877.

| # | Change | Episodes | C | G | D | Score | Time |
|---|--------|----------|---|---|---|-------|------|
| 1 | SB3 PPO, default reward | 2 | 0.997 | 0.998 | 0.996 | 0.997 | 0:32 |
| 2 | + reward normalization (VecNormalize) | 20 | 1.001 | 1.001 | 1.003 | 1.001 | 2:55 |
| 3 | + cost+carbon reward | 20 | 0.986 | 1.001 | 1.010 | 0.993 | 3:23 |
| 4 | run 3, longer | 100 | 0.993 | 1.007 | 1.029 | 1.000 | 17:05 |
| 5 | run 4 + log_std_init −1 | 100 | 0.970 | 1.014 | 1.047 | 0.992 | 17:06 |
| 6 | run 5 + residual on RBC (scale 0.5) | 50 | | | | | |

## Notes

**Run 1.** Critic learned nothing (explained_variance ≈ 0, value_loss ≈ 1e4): raw rewards
are in the thousands.

**Run 2.** Reward normalization fixed the critic (explained_variance ≈ 0.9). Training
reward improved 35%, but the test score equals no-control. Check: do-nothing episode
reward = −29,256, better than training's −38,400, so the improvement was the agent
shrinking its own exploration noise (std 1.0 → 0.53), not learning a strategy.
Cause: CityLearn's default reward = −sum(max(net consumption, 0)), which has no
price or carbon term, so it can't reward shifting load out of the 4–8 pm peak.

**Run 3.** Custom reward: −grid import × (price/mean price + carbon/mean carbon).
First cost gain (C 0.986). Still improving at the end (std 0.56), so train longer.
Carbon unchanged; D slightly worse.

**Exploration.** PPO explores with Gaussian noise whose std is learned, not a fixed
ε schedule. Runs 4 vs 5 ablate its starting value (log_std_init 0 → std 1.0, vs −1 → std 0.37).

**Runs 4–5.** 5× more training didn't help: training reward flattened over the last
~30 years in both runs (≈ −67k and ≈ −65k). Starting with less noise (std 0.37) cut
cost more (C 0.970 vs 0.993) but made carbon and grid shape worse (G 1.014, D 1.047).
Late training was unstable: approx_kl 0.03–0.04 and clip_fraction ≈ 0.3, about 2× earlier
runs, so the learning rate may be too high. Conclusion: PPO from scratch settles near
no-control and can't find the RBC's daily schedule on its own.
5× more training didn't beat no-control in the test score (1.000 and 0.992). Note: SB3's
ep_rew_mean is a 100-episode moving average, so in these 100-episode runs it is a
cumulative average and looks flatter than the true learning curve (fixed for later runs
with stats_window_size=5). Figure: docs/figures/std_ablation.png.

**Next: residual RL.** Action = RBCBasicPolicy action + 0.5 × PPO correction
(residual policy learning: Silver et al. 2018; Johannink et al. 2019). A zero
correction reproduces the RBC (0.877), so PPO only has to learn improvements.

**Run 6 plan.**
- Sanity check (src/check_residual.py): zero correction should reproduce the RBC,
  score ≈ 0.877 (C ≈ 0.861, G ≈ 0.893). If not, the wrapper is wrong — fix before training.
- Hypothesis: residual PPO (cost+carbon reward, log_std_init −1, scale 0.5, 50 episodes)
  scores below 0.877, i.e., RL improves on the rule.
- If it doesn't beat 0.877: try a smaller scale (0.2) or a lower learning rate (approx_kl was high).