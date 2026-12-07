# Setup

## Requirements
- Python 3.10 or newer
- No GPU needed for the RL agent; a GPU speeds up the LSTM forecaster.

## Install
    git clone https://github.com/danabrooks31/solar-battery-rl.git
    cd solar-battery-rl
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

CityLearn downloads the challenge datasets by name the first time they are used.

## Run
_TODO: evaluate, train, dashboard commands._

## Duke cluster (optional)
_TODO: Slurm job-array script for sweeps._


## macOS notes (forecaster)

LightGBM needs the OpenMP runtime, which pip does not install on macOS. Install it with Homebrew first:

    brew install libomp

Without it, `import lightgbm` fails with `Library not loaded: @rpath/libomp.dylib`.

PyTorch and LightGBM each ship a different OpenMP library, and loading both in one Python process crashes with a segmentation fault on macOS. The forecaster therefore runs one model per call:

    python src/forecast.py --model lightgbm
    python src/forecast.py --model mlp

Each run saves `docs/forecast_mae_<model>.csv`. The second run also writes the combined table `docs/forecast_mae.csv`.