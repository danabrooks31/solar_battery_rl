# Solar Battery RL: AI Battery Manager for a Solar Neighborhood

A reinforcement-learning agent that decides, hour by hour, when homes with solar panels should charge or discharge their batteries, to cut electricity cost and carbon emissions. Evaluated on the CityLearn Challenge 2022 neighborhood and compared against the challenge's published baselines.

**Research question:** Can a reinforcement-learning agent that sees short-term forecasts of solar and demand cut a neighborhood's electricity cost and carbon emissions more than the CityLearn Challenge 2022 baselines?

## What it Does

_TODO (one paragraph): the problem, what the agent controls, what it sees, how it is trained (custom PPO + forecaster), and the headline result._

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
| Rule-based | _TODO_ | | | |
| SB3 PPO | _TODO_ | | | |
| Custom PPO | _TODO_ | | | |
| Custom PPO + forecaster | _TODO_ | | | |
| Challenge participant median ([Nweye et al. 2023](https://proceedings.mlr.press/v220/nweye23a/nweye23a.pdf)) | 0.792 | 0.940 | 0.996 | 0.907 |
