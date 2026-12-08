# Experiment log

All runs: CityLearn 3.9.3, citylearn_challenge_2022_phase_1 (Buildings 1-5), central agent (5 batteries),
eval = 1 deterministic year (no exploration noise), seed 0.
Score = (C + G) / 2, normalized to no-control = 1.0, lower is better.
C = electricity cost, G = carbon emissions, D = grid shape (ramping + load factor; reported, not in the score).
Targets: no-control 1.000, rule-based controller (RBC) 0.877. What the RBC does: [rbc_reference.md](rbc_reference.md).

**Contents:** SB3 PPO runs (1-9) · Custom PPO runs (P1-P4) · Notes · Sweep 1 (noise x scale x seed) ·
Sweep 2 and 3 (ramp penalty) · Phase 2 generalization · Error analysis (cost and carbon) · Forecaster ·
Oracle forecast test · Ablation summary

## SB3 PPO runs

| # | Change | Episodes | C | G | D | Score | Train time (min:sec) |
|---|--------|----------|---|---|---|-------|------|
| 1 | SB3 PPO, default reward | 2 | 0.997 | 0.998 | 0.996 | 0.997 | 0:32 |
| 2 | + reward normalization (VecNormalize) | 20 | 1.001 | 1.001 | 1.003 | 1.001 | 2:55 |
| 3 | + cost+carbon reward | 20 | 0.986 | 1.001 | 1.010 | 0.993 | 3:23 |
| 4 | run 3, longer | 100 | 0.993 | 1.007 | 1.029 | 1.000 | 17:05 |
| 5 | run 4 + log_std_init −1 | 100 | 0.970 | 1.014 | 1.047 | 0.992 | 17:06 |
| 6 | run 5 + residual on RBC (scale 0.5, lr 3e-4) | 50 | 0.904 | 0.952 | 1.066 | 0.928 | 11:28 |
| 7 | residual, scale 0.2, lr 3e-4 | 50 | 0.876 | 0.919 | 1.067 | 0.897 | |
| 8 | residual, scale 0.2, lr 1e-4 | 50 | 0.873 | 0.915 | 1.054 | 0.894 | |
| 9 | run 8, longer | 200 | 0.885 | 0.927 | 1.056 | 0.906 | 44:49 |

## Custom PPO runs (src/ppo.py + src/train_ppo.py)

| # | Change | Episodes | C | G | D | Score | Train time (min:sec) |
|---|--------|----------|---|---|---|-------|------|
| P1 | quick check: residual, scale 0.2, lr 3e-4 | 2 | 0.864 | 0.895 | 1.045 | 0.880 | |
| P2 | same settings as SB3 run 8 (scale 0.2, lr 1e-4, log-std -1) | 50 | 0.885 | 0.922 | 1.047 | 0.904 | 11:48 |
| P3 | P2 + less noise (log-std -2) + LR decay to 0 | 50 | 0.864 | 0.898 | 1.041 | 0.881 | 12:12 |
| P4 | P3 config, longer | 150 | 0.867 | 0.905 | 1.047 | 0.886 | 34:55 |

## Notes

**Run 1.** Critic learned nothing (explained_variance ≈ 0, value_loss ≈ 1e4): unscaled rewards
(about -29,000 per simulated year) give value targets far too large for the critic to fit.

**Run 2.** Reward normalization fixed the critic (explained_variance ≈ 0.9). Training
reward improved 35%, but the test score equals no-control. Check: do-nothing episode
reward = −29,256, better than training's −38,400, so the improvement was the agent
shrinking its own exploration noise (std 1.0 → 0.53), not learning a strategy.
Cause: CityLearn's default reward = −sum(max(net consumption, 0)), which has no
price or carbon term, so it can't reward shifting load out of the 4–8 pm peak.

**Run 3.** Custom reward: −grid import × (price/mean price + carbon/mean carbon).
First cost gain (C 0.986). Carbon unchanged; D slightly worse.

**Exploration.** PPO explores with Gaussian noise whose std is learned, not a fixed
ε schedule. Runs 4 vs 5 ablate its starting value (log_std_init 0 → std 1.0, vs −1 → std 0.37).

**Runs 4–5.** 5× more training didn't beat no-control in the test score (1.000 and 0.992).
Starting with less noise cut cost more (C 0.970 vs 0.993) but made carbon and grid shape
worse (G 1.014, D 1.047). Late training was unstable (approx_kl 0.03–0.04). Note: SB3's
ep_rew_mean is a 100-episode moving average, so in these 100-episode runs it is a
cumulative average and looks flatter than the true learning curve (fixed for later runs
with stats_window_size=5). Figure: docs/figures/std_ablation.png.
Conclusion: PPO from scratch settles near no-control and can't find the RBC's schedule.

**Residual RL.** Action = RBCBasicPolicy action + scale × PPO correction (residual policy
learning: Silver et al. 2018; Johannink et al. 2019). Sanity check (src/check_residual.py):
zero correction gives C 0.861, G 0.893, D 1.045, score 0.877, identical to the RBC.

**Run 6.** Hypothesis (residual PPO < 0.877) failed: 0.928. Diagnosis
(src/compare_reward.py), one year on the cost+carbon reward: RBC −54,098 (0.877) vs
residual PPO −56,587 (0.928). The agent is worse on its own reward too, so reward and
score agree; the failure is optimization (corrections too large, approx_kl ≈ 0.02–0.027).

**Runs 7–8.** Shrinking the correction scale 0.5 → 0.2 cut the damage (0.928 → 0.897); a
lower learning rate added little (0.894, within single-seed noise). Learning curves
(docs/figures/residual_runs.png): both still improve slowly (≈ −58k → −57k over 50 years)
but stay ≈ 5% below the RBC's −54,098. Even small exploration noise around the rule
(±0.07) costs ≈ 4,000 reward per year: the RBC's timing is sensitive, so exploring around
it is expensive. (Run 6's curve uses the old 100-episode average, so its shape isn't comparable.)

**Run 9.** 4× longer training made the test score worse (0.906 vs 0.894), even though the
training reward kept improving (≈ −55,800 at the end, close to the RBC's −54,098).
Reward-vs-score check (src/compare_reward.py): PPO −55,440 vs RBC −54,098. PPO is worse on both reward and
score, so this is an optimization failure, not reward misalignment.
Bookkeeping: runs 8 and 9 shared a run name (no episode count), so run 9 overwrote run 8's
model and CSV log. Run 8's score and curve were recorded before. Run names now include
`_ep{episodes}`; run 9's files were renamed to `..._ep200_seed0`.

**Custom PPO (P1).** Written from scratch in four tested pieces: actor-critic networks
(LayerNorm + tanh, learned log-std, small last-layer init so residual training starts at
the RBC), rollout collection with running reward scaling, GAE (γ 0.99, λ 0.95), and the
clipped PPO update (10 epochs, minibatch 64, clip 0.2, grad-norm 0.5), matching SB3's
defaults. 2-year check: 0.880 (≈ RBC, as expected with little training); first-year reward
−58,024 vs SB3's ≈ −58,000 at the same settings, so the implementations behave alike.
- Eval-mode check on P2 (src/check_eval_mode.py): zero 0.877, mean 0.904, sample 0.933. Clipping hypothesis rejected; exploration noise costs ~3k reward/yr and likely swamps the small correction's signal.

- P3: lower noise (std 0.13) cut the exploration cost from ~4k to ~800/yr; lr decay stopped the late drift (kl fell to ~0). Best RL so far, 0.004 above RBC.
- P4: 3x longer training did not help (0.886 vs P3 0.881). Training reward peaked mid-run (-54,582 @ yr 107) then drifted back. Residual PPO plateaus around 0.88, about tied with RBC.

Figure: docs/figures/noise_decay.png (Custom PPO). Most of the P2→P3 gain is visible at year 0 (lower exploration cost); P4 peaks near year 107 and drifts back.

## Cluster sweep 1: exploration noise x correction scale x seed (Slurm job 14107335)

**What:** 18 training runs of the custom PPO residual agent, run in parallel on the Duke CS cluster
(`src/sweep.sh`, a Slurm job array). Every run used the P3 recipe (cost+carbon reward, lr 1e-4 decayed
linearly to 0, 50 simulated years) and varied three things:
- exploration noise `--log-std-init` in {-2.0, -2.5, -3.0} (initial action std of 0.13 / 0.08 / 0.05)
- correction scale `--scale` in {0.1, 0.2} (max adjustment to the RBC action per hour)
- random seed in {0, 1, 2} (different initial weights and exploration noise)

Each run was scored on the same deterministic year as every other result in this file.

**Why:** (a) check whether lower noise or a smaller correction beats P3, and (b) measure how much
results vary by seed, so a single run is not mistaken for a real improvement.

| noise (log std) | scale | seed 0 | seed 1 | seed 2 | mean ± std |
|---|---|---|---|---|---|
| -2.0 | 0.1 | 0.881 | 0.875 | 0.878 | 0.878 ± 0.003 |
| -2.5 | 0.1 | 0.880 | 0.875 | 0.878 | 0.878 ± 0.003 |
| -3.0 | 0.1 | 0.879 | 0.876 | 0.878 | 0.878 ± 0.002 |
| -2.0 | 0.2 | 0.883 | 0.877 | 0.880 | 0.880 ± 0.003 |
| -2.5 | 0.2 | 0.883 | 0.872 | 0.879 | 0.878 ± 0.006 |
| -3.0 | 0.2 | 0.881 | 0.875 | 0.878 | 0.878 ± 0.003 |
| **RBC (no learning)** | | | | | **0.877** |

**Findings:**
- All 18 runs score 0.872-0.883; the mean is 0.878, essentially tied with the RBC (0.877).
  5 runs beat the RBC; the best is 0.872.
- The seed matters more than any setting: seed 1 averages 0.875, seed 2 0.879, seed 0 0.881.
- Noise level and scale make no consistent difference (all setting means are within 0.002 of
  each other, smaller than the seed spread).
- D (ramping + load factor) is 1.037-1.046, at or slightly better than the RBC's 1.045 in
  nearly every run, even though the reward has no ramping term. This motivates reward (b).
- The same config gave 0.881 on the Mac (P3) and 0.883 on the cluster: different hardware gives
  slightly different floating-point results, another reason to report several seeds.

**Conclusion:** residual PPO with the cost+carbon reward matches, but does not reliably beat,
the rule-based controller. Config used for sweep 2: scale 0.1, log std -2.5 (best setting mean).
Final model: the single best run (log std -2.5, scale 0.2, seed 1, 0.872), checked for selection bias on phase 2 below.
Figure: docs/figures/sweep1_scores.png (each seed's score per setting, with the RBC line).


## Cluster sweep 2: reward (b), cost+carbon + ramp penalty (src/sweep_ramp.sh)

**What:** same config as the best sweep-1 setting (scale 0.1, log std -2.5, lr 1e-4 decay, 50 yrs),
trained with `CostCarbonRampReward`: cost+carbon minus `ramp_weight * |district grid use change|`.
Weights 0.5 and 1.0 (about 15% and 30% of the cost term for the RBC, from `src/check_ramp.py`), 3 seeds each.

**Why:** D (ramping + load factor) is the only KPI where the RBC is worse than no control (1.045),
and the cost+carbon reward never mentions it.

| reward | seed 0 | seed 1 | seed 2 | mean | mean D |
|---|---|---|---|---|---|
| cost+carbon (sweep 1) | 0.880 | 0.875 | 0.878 | 0.878 | 1.042 |
| + ramp, w = 0.5 | 0.879 | 0.875 | 0.878 | 0.877 | 1.041 |
| + ramp, w = 1.0 | 0.879 | 0.876 | 0.879 | 0.878 | 1.041 |

**Finding:** no measurable effect on the score or on D. Likely cause: with a residual scale of 0.1, the agent
can only shift the RBC's action by 10% per hour, while most ramping comes from the RBC's own
solar-following charge and discharge pattern. The residual constraint that stabilizes learning also limits what reward shaping can change.


## Sweep 3: ramp penalty on the full sweep-1 grid

Question: does the ramp penalty (w = 0.5) help at any setting, not just log-std -2.5 / scale 0.1?
Design: every sweep-1 setting (log-std {-2, -2.5, -3} x scale {0.1, 0.2} x seeds {0, 1, 2}) re-run with
`--reward costcarbonramp --ramp-weight 0.5`, paired with its sweep-1 twin (same setting and seed).
12 new runs (job 14139572, `src/sweep_ramp_full.sh`, ~22-26 min each, logs in `cluster/sweep3/logs/`), plus 3 from
sweep 2 (log-std -2.5, scale 0.1) and 3 earlier runs at log-std -2.5, scale 0.2.

| log-std | scale | score no ramp -> ramp | D no ramp -> ramp |
|---|---|---|---|
| -2.0 | 0.1 | 0.878 -> 0.878 | 1.042 -> 1.041 |
| -2.5 | 0.1 | 0.878 -> 0.877 | 1.042 -> 1.041 |
| -3.0 | 0.1 | 0.878 -> 0.877 | 1.043 -> 1.043 |
| -2.0 | 0.2 | 0.880 -> 0.880 | 1.042 -> 1.041 |
| -2.5 | 0.2 | 0.878 -> 0.877 | 1.040 -> 1.038 |
| -3.0 | 0.2 | 0.878 -> 0.877 | 1.041 -> 1.040 |

Result: no meaningful effect. Mean score 0.878 -> 0.878 (largest paired change 0.003, vs a seed spread of 0.011);
6/18 ramp runs beat the RBC (vs 5/18); best 0.873 (vs 0.872). D fell by 0.001 on average (lower in 10 pairs,
same in 6, higher in 2), slightly more at scale 0.2 than 0.1, consistent with the residual cap limiting how
much the agent can reshape the RBC's ramps.
Figure: docs/figures/ramp_pairs.png (each ramp run vs its sweep-1 twin; points on the diagonal = no change).

## Generalization: phase 2 (buildings 6-10, never used in training)

Same trained model (best sweep-1 run), no retraining. Phase 3 has 7 buildings, so a central agent
built for 5 batteries cannot run there (limitation; a shared per-building policy would be needed).

| controller | phase 1 (train) | phase 2 (unseen) |
|---|---|---|
| No battery control | 1.000 | 1.000 |
| Rule-based (RBC) | 0.877 | 0.871 |
| Custom residual PPO (best sweep-1 run) | 0.872 | 0.864 |

The agent beats the RBC on all three KPIs on unseen buildings, with a slightly larger margin than on its
training buildings. Phase 2 KPIs: agent C 0.848, G 0.881, D 1.037 vs RBC C 0.855, G 0.888, D 1.047.

**Selection-bias check (`src/eval_phase2_all.py`):** all 18 sweep-1 models scored on phase 2.
- Mean 0.870 +/- 0.002 vs RBC 0.871 (mean C 0.854, G 0.886, D 1.042 vs RBC 0.855, 0.888, 1.047); 11/18 models beat the RBC.
- The model selected on phase 1 (std -2.5, scale 0.2, seed 1) is also the best of all 18 on phase 2 (0.864).
- All six seed-1 models are the top group on both phases, so seed-to-seed differences are real policy
  differences that transfer to new buildings, not evaluation noise.
- (The 2-year cluster setup test model was removed from `cluster/sweep1/models/`, so the script reads exactly the 18 sweep models.)

**Conclusion:** the method ties the RBC on average and the selected model beats it on unseen buildings
by 0.007, on all three KPIs.

## Error analysis: when does the agent beat the RBC? (`src/error_analysis.py`)

Best model vs RBC on phase 1, hourly district cost = grid import x price; hourly carbon = grid import x grid carbon intensity.
Figures: `docs/figures/saving_by_hour.png`, `saving_by_month.png`, `battery_cycle.png`, `carbon_by_hour.png`,
`carbon_by_month.png`, `carbon_intensity_by_hour.png`.

- **Total:** RBC $6,791/yr, PPO $6,731/yr (saves $60, 0.9%). No control costs about $7,890, so the RBC saves
  about $1,100 and the agent adds about 5% more on top. PPO is cheaper in 48% of hours, more expensive in 29%, tied in 23%.
- **By hour:** the agent loses money at midday (hours 9-17, about -$47 total) and saves in the evening (hours 18-24,
  biggest at hour 20, the end of the 16-20 peak-price window) and overnight (hours 1-8, about +$55).
- **Battery cycle:** the agent's average charge is lower than the RBC's at every hour. The RBC keeps a 22-27% buffer
  overnight that it never uses; the agent drains to about 15%, then refills more at midday.
- **Interpretation:** the agent learned deeper cycling. It discharges more during expensive evening and night
  hours and recharges more at midday, sometimes buying grid power to do so (the RBC is designed to charge from
  solar surplus and does about 80% of its charging that way, see rbc_reference.md). That trade is net positive.
- **By month:** the agent saves money in all 12 months. Gains are largest in spring (Mar-May) and fall (Oct-Nov),
  when moderate solar makes a fixed rule least suitable, and smallest in January (little solar to shift).
- **Carbon:** RBC 3,691 kg CO2/yr, PPO 3,664 kg (27 kg less, 0.7%), with the same hour-of-day pattern as cost.
  Grid carbon intensity is lowest at night (about 0.13) and highest at 5-8 pm (about 0.18). In January and December
  the agent is slightly worse on carbon: moving purchases from night to midday trades clean night power for
  dirtier midday power when there is little solar.

## Forecaster

`src/forecast.py`: predicts each home's load and solar 1 to 6 hours ahead. Trained on the phase_1 homes (Buildings 1-5), tested on the unseen phase_2 homes (Buildings 6-10). Features: calendar of the target hour + the last 24 hourly values. Both models trained on absolute error (L1). Metric: MAE in kWh.

| Target | Horizon | Same as now | Same hour yesterday | LightGBM | MLP (Adam) |
|---|---|---|---|---|---|
| Load | +1h | 0.509 | 0.659 | **0.457** | 0.463 |
| Load | +3h | 0.797 | 0.659 | **0.565** | 0.569 |
| Load | +6h | 0.939 | 0.659 | **0.575** | 0.577 |
| Solar | +1h | 0.238 | 0.166 | **0.071** | 0.072 |
| Solar | +3h | 0.645 | 0.166 | **0.114** | 0.115 |
| Solar | +6h | 1.150 | 0.166 | **0.132** | 0.135 |

Full table: `docs/forecast_mae.csv`.

- Both models beat the best baseline at every horizon: solar by 57% (+1h) to 21% (+6h), load by 10-19%.
- Solar is far more predictable than load (weather and sun position vs household behaviour).
- LightGBM and the MLP are within 0.01 kWh everywhere (one seed each), so they are comparable. Trees are slightly ahead and need no feature scaling or early stopping, consistent with tree models being strong on tabular data.
- macOS: PyTorch and LightGBM ship conflicting OpenMP libraries, so the script runs one model per call (see SETUP.md).

## Oracle forecast ablation

Question: would forecasts help the agent? Upper-bound test: `src/oracle.py` appends each home's TRUE net demand (load - solar) at +1, +3 and +6 h (15 extra inputs, scaled by 5 kWh) to the observation. Same config as the best model (residual 0.2, log-std -2.5, lr 1e-4 with decay, 50 years), 3 seeds, `--oracle` flag.

| Seed | No forecast (sweep 1) | Perfect forecast |
|---|---|---|
| 0 | 0.883 | 0.881 |
| 1 | 0.872 | 0.877 |
| 2 | 0.879 | 0.880 |
| Mean | 0.878 | 0.879 |

No effect: the difference (0.001) is far below the seed spread (0.011). Since a perfect forecast does not help, the real LightGBM/MLP forecasts were not fed to the agent. Together with the ramp-penalty result, this points to the residual cap (not information) as the bottleneck.

## Ablation summary

Final system: residual PPO (RBC + 0.2 x learned correction), cost+carbon reward, log-std -2.5, lr 1e-4 with linear decay, 50 training years. Score = mean(C, G) on phase_1, lower is better (no control = 1.000, RBC = 0.877). Each row changes one piece of the final system.

| Change from the final system | Score | Seeds | Effect | Source |
|---|---|---|---|---|
| **Final system** | **0.878** (best 0.872) | 3 | reference | sweep 1 |
| Remove the residual (agent sets the full battery action) | 0.992-1.000 | 1 | **much worse**: no better than no control | SB3 runs 4-5 |
| More exploration noise (log-std -1) and no LR decay | 0.904 | 1 | **worse** | custom PPO P2 vs P3 |
| Even less noise (log-std -3 instead of -2.5) | 0.878-0.880 | 3 each | none | sweep 1 |
| Smaller residual (scale 0.1 instead of 0.2) | 0.878-0.880 | 3 each | none | sweep 1 |
| Add a ramp penalty to the reward (reward b) | 0.878 (18 pairs, every sweep-1 setting) | 3 each | none | sweeps 2-3 |
| Add perfect forecasts of net demand (+1/3/6 h) | 0.879 | 3 | none | oracle test |
| Train 3x longer (150 years) | 0.886 vs 0.881 | 1 | **worse** | P4 vs P3 |
| Swap the custom PPO for Stable-Baselines3 PPO (same config) | 0.894 vs 0.904 | 1 | same range | SB3 run 8 vs P2 |

**What mattered:** the residual structure (the single biggest effect, ~0.99 to ~0.88) and low exploration noise with LR decay (0.904 to 0.881). **What did not:** reward shaping for ramps, perfect forecasts, noise below log-std -2, and the residual scale. Longer training hurt. The seed (0.872 to 0.883) moved the score more than any setting except the residual and the noise level.