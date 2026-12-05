# Solar Battery RL: AI Battery Manager for a Solar Neighborhood

A reinforcement-learning agent that decides, hour by hour, when homes with solar panels should charge or discharge their batteries, to cut electricity cost and carbon emissions. Evaluated on the CityLearn Challenge 2022 neighborhood and compared against the challenge's published baselines.

**Research question:** Can a reinforcement-learning agent that sees short-term forecasts of solar and demand cut a neighborhood's electricity cost and carbon emissions more than the CityLearn Challenge 2022 baselines?

## What it Does

_TODO (one paragraph): the problem, what the agent controls, what it sees, how it is trained (custom PPO + forecaster), and the headline result._

The homes pay a time-of-use tariff: about $0.21/kWh most of the day, but $0.40 to $0.54/kWh from 4 to 9 pm (1,825 peak hours a year). Their solar peaks at midday, when power is cheap, so a battery that stores midday solar and spends it in the evening peak can cut bills and grid carbon.

## Quick Start

_TODO: install, evaluate, train and dashboard commands._ Full setup in [SETUP.md](SETUP.md).

## Video Links

- Demo (3-5 min): _TODO_
- Technical walkthrough (5-10 min): _TODO_

## Method

**Environment.** CityLearn 3.9.3, CityLearn Challenge 2022 phase 1 data (5 buildings with
solar panels and batteries). One central agent controls all 5 batteries, one action per hour.

**Learner.** PPO (Stable-Baselines3), an actor-critic method: the actor chooses battery
actions and the critic predicts future reward to reduce learning noise. Rewards are
normalized (VecNormalize).

**Reward.** Our own cost+carbon reward: −grid import × (price / mean price + carbon / mean
carbon). CityLearn's default reward ignores price and carbon, and PPO trained on it matched
no-control (see docs/experiments.md).

**Residual RL.** Pure PPO plateaued near no-control (score ≈ 0.99). So the policy outputs a
bounded correction to CityLearn's rule-based controller: action = RBC + 0.5 × PPO
(residual policy learning; Silver et al. 2018, Johannink et al. 2019). Learning starts at
the RBC's score (0.877), and we credit RL only for improvement beyond it.

## Evaluation

All policies are run for one simulated year (8,759 hourly steps) on the CityLearn Challenge 2022 `phase_1` homes (5 homes, Fontana, CA) with CityLearn 3.9.3, and scored with the challenge's metrics. Each metric is normalized to the same homes with no battery control (1.0 = no change; lower is better):

- **C (cost):** total electricity cost
- **G (carbon):** total grid carbon emissions
- **D (grid):** mean of ramping and monthly (1 − load factor), i.e. how spiky grid demand is
- **Score:** (C + G) / 2, the 2022 challenge score

| Policy | C (cost) | G (carbon) | D (grid) | Score |
| --- | --- | --- | --- | --- |
| No control | 1.000 | 1.000 | 1.000 | 1.000 |
| Random (seed 0) | 1.819 | 1.890 | 4.534 | 1.854 |
| Rule-based (CityLearn RBCBasicPolicy) | 0.861 | 0.893 | 1.045 | 0.877 |
| SB3 PPO | _TODO_ | | | |
| Custom PPO | _TODO_ | | | |
| Custom PPO + forecaster | _TODO_ | | | |
| 2022 participant median ([Nweye et al. 2023](https://proceedings.mlr.press/v220/nweye23a/nweye23a.pdf)) | 0.792 | 0.940 | 0.996 | 0.907 |

**Key findings so far**
- The rule-based controller cuts cost 14% and carbon 11%, but makes grid demand spikier (D = 1.045). Our RL agent aims to beat its score of 0.877 while keeping D below 1.0.
- The rule-based score (0.877) already beats the 2022 participant median (0.907). That comparison is approximate (CityLearn 3.9.3 vs. 1.3.6 used in the challenge, and training homes vs. held-out homes), so the main target is the rule-based controller.

Raw results: [`docs/baseline_results.json`](docs/baseline_results.json). Data notes: [`docs/data_notes.md`](docs/data_notes.md).