# src/: what each file is for

Run every command from the repo root (the folder with the main README). Results are logged in
[docs/experiments.md](../docs/experiments.md), and the headline numbers come from `python src/eval_ood.py`.

## The task: environment, reward, scoring
| File | What it does | Why it exists |
|---|---|---|
| `evaluate.py` | Builds the CityLearn simulator, plays one full year with any controller, and scores it: cost (C), carbon (G), grid shape (D); score = (C+G)/2 | One shared, fair way to score every controller |
| `rewards.py` | `CostCarbonReward`: minus grid import x (price/avg + carbon/avg). `CostCarbonRampReward`: same plus a penalty on hour-to-hour jumps | CityLearn's default reward ignores price and carbon, so an agent can't learn when to buy |
| `residual.py` | `ResidualRBCWrapper`: final battery action = rule-based action + scale x PPO output | Learning from scratch failed; correcting a working rule starts from 0.877 instead of 1.0 |
| `baselines.py` | Scores no control (1.000), random (1.854) and CityLearn's rule-based controller (0.877) | The bars any learned agent has to beat |

## The agent: PPO
| File | What it does | Why it exists |
|---|---|---|
| `ppo.py` | My PPO from scratch: actor-critic network (Gaussian policy, LayerNorm), rollouts, GAE advantages, clipped update, gradient clipping | To see and control what happens inside training (this is how the noise problem was found) |
| `train_ppo.py` | Trains `ppo.py` for N simulated years (options: noise level, correction scale, learning-rate decay, reward, perfect forecasts), saves the model, prints its score | The script behind every custom-PPO run and the cluster sweeps |
| `train_sb3.py` | Trains Stable-Baselines3's library PPO on the same task; also holds `make_sb3_env`, which every other script uses to build the environment | The first approach (from scratch), and the library-vs-mine comparison |

## Experiments and checks
| File | What it does | Result |
|---|---|---|
| `check_reward.py` | Shows CityLearn's default reward on a do-nothing year | It only counts energy bought |
| `check_residual.py` | Residual wrapper with zero correction | Reproduces the rule exactly, 0.877 |
| `compare_reward.py` | Compares the rule and a trained agent on my own reward | Agent worse on its own reward, so training (not the reward) was the problem |
| `check_eval_mode.py` | Plays one model with zero / mean / noisy actions | 0.877 / 0.904 / 0.933: the noise was drowning the signal |
| `check_ramp.py` | Measures the ramp penalty's size next to the cost term | Picked the penalty weight (~30%) |
| `oracle.py` | Wrapper that gives the agent the TRUE future net demand (+1/+3/+6 h) | Perfect forecasts: 0.879 vs 0.878, no gain |
| `sweep.sh`, `sweep_ramp.sh`, `sweep_ramp_full.sh` | Slurm job arrays for the Duke cluster (18-run sweep, ramp sweeps) | Mean 0.878, best 0.872; ramp penalty: no effect |

## Evaluation and analysis
| File | What it does | Result |
|---|---|---|
| `eval_ood.py` | Scores no control, the rule and my agent on phase 1 (training homes) and phase 2 (unseen homes) | Phase 1: 0.872 vs 0.877; phase 2: 0.864 vs 0.871 |
| `eval_phase2_all.py` | Scores all 18 sweep models on the unseen homes | 11/18 beat the rule; their average beats it on C, G and D |
| `error_analysis.py` | Hour-by-hour cost and carbon of my agent vs the rule; makes the by-hour, by-month and battery charts | Saves about $60/yr and 27 kg CO2; deeper cycling, saves at night and evening |
| `forecast.py` | 1-6 h load and solar forecaster: LightGBM or a small neural net vs two simple baselines | Beats them by up to 57% (solar) |

## Dashboard and figures
| File | What it does |
|---|---|
| `simulate.py` | Runs one year with a chosen controller and returns hourly data + scores (back end of the app) |
| `app.py` | The Streamlit dashboard (live at https://solar-battery-rl.streamlit.app/) |
| `plot_curves.py`, `plot_sweep.py`, `plot_ramp_pairs.py` | Make the training-curve, sweep and ramp charts in docs/figures/ |
