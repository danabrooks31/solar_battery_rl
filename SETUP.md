# Setup

Everything runs on a laptop CPU. A GPU is not needed. Requires Python 3.10 or newer (tested on macOS with Apple silicon and Python 3.13.5, and on the Duke CS cluster with Linux and Python 3.14).

## 1. Install

    git clone https://github.com/danabrooks31/solar_battery_rl.git
    cd solar_battery_rl
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

**macOS only:** LightGBM needs the OpenMP runtime, which pip does not install. Run `brew install libomp` first ([Homebrew](https://brew.sh)). Without it, `import lightgbm` fails with `Library not loaded: @rpath/libomp.dylib`.

**Data:** none to download by hand. CityLearn downloads the CityLearn Challenge 2022 datasets (`citylearn_challenge_2022_phase_1` and `_phase_2`) automatically the first time a script uses them, so the first run needs internet.

**Run every command from the repository root.** Scripts use paths like `models/` and `docs/` relative to it. Every training and evaluation script prints its options with `--help`.

## 2. Quick check (about 1 minute)

    python src/train_ppo.py --episodes 2 --residual --scale 0.2 --lr 1e-4 --log-std-init -2.5 --lr-decay --seed 0

It should print two `year` lines and a score near 0.88. If it does, CityLearn, PyTorch and the PPO code all work.

## 3. Reproduce the results

Scores are mean(cost, carbon) relative to no battery control (1.000). Lower is better.

| Result | Command | Time (Mac CPU) | Expected |
|---|---|---|---|
| **Headline results:** all three controllers on the training homes (phase 1) and unseen homes (phase 2), using the saved best model | `python src/eval_ood.py` | ~2 min | phase 1: RBC 0.877, agent 0.872; phase 2: RBC 0.871, agent 0.864 |
| Baselines (no control, random, rule-based) | `python src/baselines.py` | ~1 min | 1.000 / 1.854 / 0.877 |
| Train the best agent (residual PPO, seed 1) | `python src/train_ppo.py --episodes 50 --residual --scale 0.2 --lr 1e-4 --log-std-init -2.5 --lr-decay --seed 1` | ~12-15 min | 0.872 |
| Hyperparameter sweep (18 runs) | `sbatch src/sweep.sh` (Slurm) | ~1 h per run | mean 0.878 |
| Ramp-penalty reward sweep (6 runs) | `sbatch src/sweep_ramp.sh` (Slurm) | ~1 h per run | mean 0.877-0.878 |
| Perfect-forecast ablation | add `--oracle` to the training command (seeds 0, 1, 2) | ~15 min | mean 0.879 |
| Error analysis plots | `python src/error_analysis.py` | ~2 min | figures in `docs/figures/` |
| Load and solar forecaster | see below | ~3 min | `docs/forecast_mae.csv` |
| Dashboard | `streamlit run src/app.py` | ~1 min first load | opens in the browser |

RL training is sensitive to the random seed: other seeds score 0.872-0.883 with the same settings (see `docs/experiments.md`). Small differences between machines are normal.

The Slurm scripts are set up for the Duke CS cluster (partition `compsci`). On another cluster, change the `#SBATCH` lines at the top. Without a cluster, run the same `train_ppo.py` commands one at a time.

The trained best model is included as `models/best_residual_ppo.pt`, so the dashboard and evaluation scripts work without retraining.

### Forecaster (macOS note)

PyTorch and LightGBM ship different OpenMP libraries, and loading both in one Python process crashes with a segmentation fault on macOS. The forecaster therefore runs one model per call:

    python src/forecast.py --model lightgbm
    python src/forecast.py --model mlp

Each run saves `docs/forecast_mae_<model>.csv`. The second run also writes the combined table `docs/forecast_mae.csv`.

## 4. Live dashboard

https://solar-battery-rl.streamlit.app/

Free Streamlit apps go to sleep after a few days without visitors. If you see a "wake up" button, click it and wait about a minute. The first load simulates three full years, then the results are cached.

## Troubleshooting

- **`Library not loaded: @rpath/libomp.dylib`**: run `brew install libomp` (macOS).
- **`segmentation fault` in `forecast.py`**: run with `--model lightgbm` and `--model mlp` separately (see above).
- **`FileNotFoundError` for `models/...` or `docs/...`**: run the command from the repository root, not from `src/`.