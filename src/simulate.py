"""Run one simulated year with a chosen controller; return hourly data and KPIs.
Used by the Streamlit dashboard (src/app.py).
AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md."""
import numpy as np
import pandas as pd
import torch
from evaluate import DEFAULT_DATASET, score

from ppo import ActorCritic
from train_sb3 import make_sb3_env

CONTROLLERS = ["No battery control", "Rule-based (RBC)", "Residual PPO (ours)"]
BEST_MODEL = "models/best_residual_ppo.pt"
BEST_SCALE = 0.2


# [RUBRIC #2] Web app back end: runs the trained PPO model (models/best_residual_ppo.pt) for a full year
def run_year(controller, model_path=BEST_MODEL, scale=BEST_SCALE, dataset=DEFAULT_DATASET):
    residual = controller != "No battery control"  # RBC and PPO both run on top of the rule
    env = make_sb3_env(dataset, residual=residual, scale=scale)

    net = None
    if controller == "Residual PPO (ours)":
        net = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0])
        net.load_state_dict(torch.load(model_path))
        net.eval()

    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        if net is None:
            action = np.zeros(env.action_space.shape)  # zero correction: RBC alone (or no control)
        else:
            with torch.no_grad():
                action = net.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()  # the trained model's correction
            action = np.clip(action, env.action_space.low, env.action_space.high)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    city = env.unwrapped
    kpis = score(city.evaluate())
    n = len(city.net_electricity_consumption)
    df = pd.DataFrame({
        "grid_kwh": city.net_electricity_consumption,  # hourly data for the dashboard charts
        "price": city.buildings[0].pricing.electricity_pricing[:n],
        "carbon": city.buildings[0].carbon_intensity.carbon_intensity[:n],
    })
    for i, b in enumerate(city.buildings):
        df[f"battery_b{i + 1}"] = b.electrical_storage.soc[:n]  # battery charge of each home
    sim = city.buildings[0].energy_simulation
    df["hour"] = sim.hour[:n]
    df["month"] = sim.month[:n]
    env.close()
    return df, kpis


if __name__ == "__main__":
    for c in CONTROLLERS:
        df, k = run_year(c)
        print(f"{c:22s} score={k['score']:.3f}  C={k['C']:.3f} G={k['G']:.3f} D={k['D']:.3f}  rows={len(df)}")