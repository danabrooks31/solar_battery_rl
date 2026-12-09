# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
"""Train Stable-Baselines3 PPO on CityLearn and score it with the 2022 challenge metrics.

Options: reward (default or cost+carbon), initial exploration noise, and residual RL
on top of CityLearn's rule-based controller."""
import argparse

from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from rewards import CostCarbonReward, CostCarbonRampReward

from evaluate import DEFAULT_DATASET, score
from residual import ResidualRBCWrapper  # NEW
from rewards import CostCarbonReward

STEPS_PER_YEAR = 8759


def make_sb3_env(dataset=DEFAULT_DATASET, reward="default", residual=False, scale=0.5, ramp_weight=0.5):
    env = CityLearnEnv(dataset, central_agent=True)  # one agent controls all 5 batteries
    if reward in ("costcarbon", "costcarbonramp"):
        b = env.buildings[0]
        means = dict(
            mean_price=float(b.pricing.electricity_pricing.mean()),
            mean_carbon=float(b.carbon_intensity.carbon_intensity.mean()),
        )
        if reward == "costcarbon":
            env.reward_function = CostCarbonReward(env.get_metadata(), **means)  # my reward instead of CityLearn's default
        else:
            env.reward_function = CostCarbonRampReward(env.get_metadata(), ramp_weight=ramp_weight, **means)
    if residual:
        env = ResidualRBCWrapper(env, scale=scale)  # residual mode: rule + correction
    env = NormalizedObservationWrapper(env)  # scale observations (and sin/cos for time)
    env = StableBaselines3Wrapper(env)
    return env


def evaluate_model(model, dataset=DEFAULT_DATASET, residual=False, scale=0.5):  # NEW: residual input
    env = make_sb3_env(dataset, residual=residual, scale=scale)  # NEW: test with the same setup as training
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)  # score with no exploration noise
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    result = score(env.unwrapped.evaluate())
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reward", choices=["default", "costcarbon"], default="default")
    parser.add_argument("--log-std-init", type=float, default=0.0)
    parser.add_argument("--residual", action="store_true")  # NEW: on/off switch
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    res_tag = f"_res{args.scale}" if args.residual else ""
    run_name = f"sb3_ppo_{args.reward}_std{args.log_std_init}{res_tag}_lr{args.lr}_ep{args.episodes}_seed{args.seed}"    
    env = DummyVecEnv([lambda: Monitor(make_sb3_env(reward=args.reward, residual=args.residual, scale=args.scale))])    
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)  # scale rewards so training is stable
    # [RUBRIC #9] Compared approaches: library PPO (Stable-Baselines3) vs my own PPO (ppo.py), same task
    model = PPO("MlpPolicy", env, seed=args.seed, verbose=1, stats_window_size=5, learning_rate=args.lr, policy_kwargs=dict(log_std_init=args.log_std_init))
    model.set_logger(configure(f"runs/{run_name}", ["stdout", "csv"]))
    model.learn(total_timesteps=args.episodes * STEPS_PER_YEAR)  # one episode = one simulated year
    model.save(f"models/{run_name}.zip")
    env.close()

    r = evaluate_model(model, residual=args.residual, scale=args.scale)
    print(f"{run_name}  C={r['C']:.3f} G={r['G']:.3f} D={r['D']:.3f} score={r['score']:.3f}")  # NEW: shows run name


if __name__ == "__main__":
    main()