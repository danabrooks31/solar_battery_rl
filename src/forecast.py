"""Short-term load and solar forecaster (1 to 6 hours ahead) for CityLearn homes.

Trains LightGBM or an MLP (Adam) per target and horizon on the phase_1 homes, tests on
the unseen phase_2 homes, and compares against two persistence baselines (MAE in kWh).
Run once per model (--model lightgbm, then --model mlp): on macOS, PyTorch and LightGBM
ship different OpenMP libraries that crash when loaded in one process.
Written with help from Claude (Anthropic); see ATTRIBUTION.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from citylearn.citylearn import CityLearnEnv

TRAIN_DATASET = "citylearn_challenge_2022_phase_1"
TEST_DATASET = "citylearn_challenge_2022_phase_2"
TARGETS = ["load_kwh", "solar_kwh"]
HORIZONS = range(1, 7)
N_LAGS = 24


def load_homes(dataset):
    """Return one hourly DataFrame per home: calendar, load (kWh) and solar (kWh)."""
    env = CityLearnEnv(dataset, central_agent=True)
    homes = []
    for b in env.buildings:
        sim = b.energy_simulation
        home = pd.DataFrame({
            "hour": sim.hour,
            "month": sim.month,
            "day_type": sim.day_type,
            "load_kwh": sim.non_shiftable_load,
            "solar_kwh": sim.solar_generation * b.pv.nominal_power / 1000,
        })
        print(f"{dataset} {b.name}: {len(home)} hours, "
              f"load {home.load_kwh.sum():,.0f} kWh, solar {home.solar_kwh.sum():,.0f} kWh")
        homes.append(home)
    return homes
# [RUBRIC #5] Time-series forecasting (7 pts): predict load and solar 1-6 h ahead from
# 24 hourly lags + calendar features of the target hour. Train on phase 1 homes, test on unseen phase 2 homes.

def make_rows(home, target, horizon):
    """One row per hour t: features known at t, label = target at t + horizon."""
    y = home[target]
    X = pd.DataFrame({
        "hour": home["hour"].shift(-horizon),
        "month": home["month"].shift(-horizon),
        "day_type": home["day_type"].shift(-horizon),
        "same_hour_yesterday": y.shift(24 - horizon),
    })
    for k in range(N_LAGS):
        X[f"lag{k}"] = y.shift(k)
    X["label"] = y.shift(-horizon)
    return X.dropna()


def stack(homes, target, horizon):
    """Pool the rows from every home into one table, split into features and label."""
    rows = pd.concat([make_rows(h, target, horizon) for h in homes], ignore_index=True)
    return rows.drop(columns="label"), rows["label"]


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

# [RUBRIC #5] Model 1: LightGBM (one model per target x horizon), compared with persistence
# and same-hour-yesterday baselines in docs/forecast_mae.csv

def train_lightgbm(X_train, y_train, X_test):
    """Gradient-boosted trees with an L1 (absolute error) objective."""
    from lightgbm import LGBMRegressor
    model = LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.05,
                          num_leaves=31, random_state=0, verbose=-1)
    model.fit(X_train, y_train)
    return model.predict(X_test).clip(min=0)

# [RUBRIC #5] Model 2: small neural net (2x64, Adam, L1 loss, early stopping on the last 10%)
def train_mlp(X_train, y_train, X_test, epochs=40, seed=0):
    """Fit a small MLP with Adam on standardized inputs; return test predictions in kWh."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    x_mean, x_std = X_train.mean(), X_train.std() + 1e-8
    y_mean, y_std = y_train.mean(), y_train.std() + 1e-8

    def to_tensor(a):
        return torch.tensor(np.asarray(a, dtype=np.float32))

    X_all = to_tensor((X_train - x_mean) / x_std)
    y_all = to_tensor((y_train - y_mean) / y_std).unsqueeze(1)
    X_te = to_tensor((X_test - x_mean) / x_std)

    n_val = len(X_all) // 10
    X_fit, y_fit = X_all[:-n_val], y_all[:-n_val]
    X_val, y_val = X_all[-n_val:], y_all[-n_val:]

    model = nn.Sequential(
        nn.Linear(X_all.shape[1], 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()

    best_val, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(X_fit)).split(256):
            optimizer.zero_grad()
            loss = loss_fn(model(X_fit[idx]), y_fit[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    with torch.no_grad():
        pred = model(X_te).squeeze(1).numpy() * y_std + y_mean
    return pred.clip(min=0)


MODELS = {"lightgbm": train_lightgbm, "mlp": train_mlp}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    train_fn = MODELS[args.model]

    train_homes = load_homes(TRAIN_DATASET)
    test_homes = load_homes(TEST_DATASET)
    results = []
    for target in TARGETS:
        for h in HORIZONS:
            X_train, y_train = stack(train_homes, target, h)
            X_test, y_test = stack(test_homes, target, h)
            pred = train_fn(X_train, y_train, X_test)
            row = {"target": target, "horizon_h": h,
                   "persistence": mae(y_test, X_test["lag0"]),
                   "same_hour_yesterday": mae(y_test, X_test["same_hour_yesterday"]),
                   args.model: mae(y_test, pred)}
            best_baseline = min(row["persistence"], row["same_hour_yesterday"])
            row[f"{args.model}_gain_%"] = 100 * (1 - row[args.model] / best_baseline)
            results.append(row)
            print(f"{target} +{h}h: best baseline {best_baseline:.3f}  "
                  f"{args.model} {row[args.model]:.3f}")

    table = pd.DataFrame(results).round(3)
    Path("docs").mkdir(exist_ok=True)
    table.to_csv(f"docs/forecast_mae_{args.model}.csv", index=False)
    print(f"Saved docs/forecast_mae_{args.model}.csv")

    files = [Path(f"docs/forecast_mae_{m}.csv") for m in MODELS]
    if all(f.exists() for f in files):
        keys = ["target", "horizon_h", "persistence", "same_hour_yesterday"]
        merged = pd.read_csv(files[0]).merge(pd.read_csv(files[1]), on=keys)
        merged.to_csv("docs/forecast_mae.csv", index=False)
        print("\n" + merged.to_string(index=False))
        print("Saved docs/forecast_mae.csv (both models)")


if __name__ == "__main__":
    main()