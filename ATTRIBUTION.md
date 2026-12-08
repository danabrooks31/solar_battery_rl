# Attribution

## AI tool use

I used **Claude (Anthropic)** throughout this project as a tutor and pair programmer, in a chat interface.
Claude did not have access to my computer or the cluster: I typed or pasted every command and every file
myself, ran all experiments, and read all results.

**What Claude did**
- Suggested the project idea list; I chose CityLearn battery control.
- Wrote first drafts of most code in `src/` (see the table below) with my guidance, explained each line, and helped debug.
- Helped draft documentation (SETUP.md, this file, the README, experiments.md entries).

**What I did**
- Ran every training run, sweep and evaluation (Mac and the Duke CS cluster) and checked every number reported.
- Made the design decisions: switching to residual RL, writing my own PPO, the sweep grid, adding an MLP to the
  forecaster, extending the ramp test to all 18 settings, adding the carbon analysis, labeling every chart.
- Debugged problems as they came up (below), edited code, and added my own comments.
- Decided how to report results honestly (for example: I do not claim to beat the paper's 0.907 median,
  because it uses a different formula).

### Per-file notes
| File(s) | Origin | My changes / debugging |
|---|---|---|
| `src/ppo.py`, `src/train_ppo.py` | Claude draft, written piece by piece | Tested each piece; added LR decay, oracle flag; my own explanatory comments |
| `src/residual.py`, `src/rewards.py`, `src/oracle.py` | Claude draft | Checked zero correction reproduces the RBC exactly (0.877) |
| `src/train_sb3.py`, `src/baselines.py`, `src/evaluate.py` | Claude draft | Fixed run names after run 9 overwrote run 8's model (added `_ep{N}`) |
| `src/forecast.py` | Claude draft | Asked for the MLP comparison; fixed a macOS crash (LightGBM + PyTorch) by running each model separately |
| `src/simulate.py`, `src/app.py` | Claude draft | Tested locally, deployed to Streamlit Cloud, fixed requirements for the cloud |
| `src/error_analysis.py`, `src/plot_*.py` | Claude draft | Requested the carbon plots, chart labels and readable axes |
| `src/check_*.py`, `src/compare_reward.py`, `src/eval_*.py` | Claude draft | Ran them and interpreted the results |
| `src/sweep*.sh` | Claude draft | Fixed cluster timeouts (`--time 02:30:00`) and buffered logs (`python -u`) |
| Docs (`SETUP.md`, `docs/experiments.md`, README) | Drafted with Claude | Edited, verified every number against the logs |

## Libraries
- CityLearn 3.9.3 (https://www.citylearn.net/): building energy simulation environment and the rule-based baseline (`RBCBasicPolicy`)
- PyTorch, Stable-Baselines3, Gymnasium, LightGBM, Streamlit, pandas, NumPy, matplotlib

## Datasets
- CityLearn Challenge 2022 datasets (`citylearn_challenge_2022_phase_1` and `_phase_2`), distributed with CityLearn.

## Papers
- K. Nweye et al., "The CityLearn Challenge 2022: Overview, Results, and Lessons Learned," PMLR 220, 2023.
- J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
- J. Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation," arXiv:1506.02438, 2016.
- T. Silver et al., "Residual Policy Learning," arXiv:1812.06298, 2018 (the residual-on-a-controller idea).
- J. L. Ba, J. R. Kiros, G. E. Hinton, "Layer Normalization," arXiv:1607.06450, 2016.
- G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," NeurIPS 2017.