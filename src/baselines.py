# AI attribution: written with Claude (Anthropic) as a tutor; see ATTRIBUTION.md.
"""Baseline policies: no control, random, and CityLearn's rule-based controller."""
import json
import numpy as np
from citylearn.agents.baseline import RBCBasicPolicy
from evaluate import make_env, run_episode, score



def main():
    results = {}
    for name in ["none", "random", "rbc"]:  # try each baseline in turn
        env = make_env()  # fresh simulator for each one
        try:
            if name == "none":
                policy = lambda obs: [np.zeros(s.shape) for s in env.action_space]  # no control: battery action 0 every hour
            elif name == "random":
                for s in env.action_space:
                    s.seed(0)  # fixed seed so the random run is repeatable
                policy = lambda obs: [s.sample() for s in env.action_space]  # random: a random action every hour
            else:
                agent = RBCBasicPolicy(env)  # CityLearn's own rule-based controller
                policy = agent.predict
            results[name] = score(run_episode(env, policy))  # play one full year, then score it
        finally:
            env.close()
        r = results[name]
        print(f"{name:7s} C={r['C']:.3f} G={r['G']:.3f} D={r['D']:.3f} score={r['score']:.3f}")
    with open("docs/baseline_results.json", "w") as f: json.dump(results, f, indent=2)  # save the numbers the README uses

if __name__ == "__main__":
    main()