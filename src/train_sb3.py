"""Train Stable-Baselines3 PPO on CityLearn and score it with the 2022 challenge metrics."""
import argparse

from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from evaluate import DEFAULT_DATASET, score

STEPS_PER_YEAR = 8759


def make_sb3_env(dataset=DEFAULT_DATASET):
    env = CityLearnEnv(dataset, central_agent=True)
    env = NormalizedObservationWrapper(env)
    env = StableBaselines3Wrapper(env)
    return env


def evaluate_model(model, dataset=DEFAULT_DATASET):
    env = make_sb3_env(dataset)
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    result = score(env.unwrapped.evaluate())
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_name = f"sb3_ppo_seed{args.seed}"
    env = make_sb3_env()
    model = PPO("MlpPolicy", env, seed=args.seed, verbose=1)
    model.set_logger(configure(f"runs/{run_name}", ["stdout", "csv"]))
    model.learn(total_timesteps=args.episodes * STEPS_PER_YEAR)
    model.save(f"models/{run_name}")
    env.close()

    r = evaluate_model(model)
    print(f"SB3 PPO  C={r['C']:.3f} G={r['G']:.3f} D={r['D']:.3f} score={r['score']:.3f}")


if __name__ == "__main__":
    main()