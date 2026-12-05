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

## Evaluation

Score = mean of normalized electricity cost (C) and carbon emissions (G); 1.0 = no battery control, lower is better. Trained on phase_1 homes, tested on unseen phase_3 homes.

| Policy | C (cost) | G (carbon) | D (grid) | Score |
| --- | --- | --- | --- | --- |
| No control | 1.000 | 1.000 | 1.000 | 1.000 |
| Random | 1.811 | 1.874 | | 1.843 |
| Rule-based (CityLearn RBCBasicPolicy) | 0.861 | 0.893 | | 0.877 |
| SB3 PPO | _TODO_ | | | |
| Custom PPO | _TODO_ | | | |
| Custom PPO + forecaster | _TODO_ | | | |
| Challenge participant median ([Nweye et al. 2023](https://proceedings.mlr.press/v220/nweye23a/nweye23a.pdf)) | 0.792 | 0.940 | 0.996 | 0.907 |



Note: the rule-based controller (0.877) already scores better than the 2022 participant median (0.907). That comparison is approximate (CityLearn 3.9.3 vs. 1.3.6 used in the challenge, and training homes vs. held-out homes), so the main target for the RL agent is to beat the rule-based controller.