# Solar Battery RL: learning to improve a home-battery rule

A reinforcement-learning agent that manages the batteries of five solar-powered homes, hour by hour, to cut
electricity cost and carbon emissions. It is built on the CityLearn Challenge 2022 benchmark and learns a small
correction on top of CityLearn's rule-based controller (residual RL), trained with a PPO implementation written for
this project.

**Live demo:** https://solar-battery-rl.streamlit.app/ (free hosting: if it shows a "wake up" button, click it and wait about a minute)

## What it Does

Five homes in Fontana, California (CityLearn Challenge 2022 data) each have rooftop solar and a battery, and pay about
$0.21-0.22/kWh most of the day but $0.40-0.54/kWh from 4 to 9 pm, while solar peaks at midday. CityLearn's built-in
rule-based controller (RBC) charges the batteries from solar surplus and ignores price and carbon. My agent keeps that rule
and learns, every hour, a small correction to it for all five batteries, using a PPO algorithm I implemented from scratch
and a reward that counts cost and carbon. The best agent beats the rule on cost, carbon and grid shape, both on the five
training homes (score 0.872 vs 0.877) and on five homes it never saw (0.864 vs 0.871), saving about $60 a year on top of
the rule; averaged over 18 training runs the method ties the rule (0.878). The project also includes a 1-6 hour load and
solar forecaster and an interactive dashboard to compare the controllers.

## Quick Start

    git clone https://github.com/danabrooks31/solar_battery_rl.git
    cd solar_battery_rl
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt          # macOS: run `brew install libomp` first

    python src/eval_ood.py                    # headline results with the saved model (~2 min)
    streamlit run src/app.py                  # dashboard in the browser

`eval_ood.py` should print RBC 0.877 / agent 0.872 on phase 1 and RBC 0.871 / agent 0.864 on phase 2. Training,
sweeps, the forecaster and every other result: see [SETUP.md](SETUP.md).

## Video Links

- Demo (4:37): [videos/demo.mp4](videos/demo.mp4) · [YouTube](https://youtu.be/5NB5m6el8vY): the problem, the live dashboard and the results, no code
- Technical walkthrough (9:51): [videos/walkthrough.mp4](videos/walkthrough.mp4) · [YouTube](https://youtu.be/Yu5E7AnSdRY): the RL set-up, the code, every experiment and its result

## Evaluation

Each controller runs one simulated year (8,759 hours) with CityLearn 3.9.3. Metrics are the 2022 challenge's, each
normalized to the same homes with no battery control (1.000 = no change, lower is better):

- **C (cost):** total electricity cost
- **G (carbon):** total grid carbon emissions
- **D (grid shape):** mean of ramping and monthly (1 − load factor); reported, not in the score
- **Score:** (C + G) / 2

**Training homes (phase 1, Buildings 1-5)**

| Controller | C | G | D | Score |
|---|---|---|---|---|
| No battery control | 1.000 | 1.000 | 1.000 | 1.000 |
| Random actions (seed 0) | 1.819 | 1.890 | 4.534 | 1.854 |
| Rule-based controller (RBC) | 0.861 | 0.893 | 1.045 | 0.877 |
| SB3 PPO from scratch (100 years) | 0.970 | 1.014 | 1.047 | 0.992 |
| SB3 PPO + residual on the RBC (scale 0.2) | 0.873 | 0.915 | 1.054 | 0.894 |
| Custom PPO + residual, mean of 18 runs | 0.863 | 0.893 | 1.042 | 0.878 |
| **Custom PPO + residual, best run** | **0.856** | **0.888** | **1.037** | **0.872** |

**Unseen homes (phase 2, Buildings 6-10, no retraining)**

| Controller | C | G | D | Score |
|---|---|---|---|---|
| Rule-based controller (RBC) | 0.855 | 0.888 | 1.047 | 0.871 |
| Custom PPO + residual, mean of 18 runs | 0.854 | 0.886 | 1.042 | 0.870 (11 of 18 beat the RBC) |
| **Custom PPO + residual, best run** | **0.848** | **0.881** | **1.037** | **0.864** |

The best run was chosen on phase 1 and is also the best of all 18 on phase 2, so the choice is not just lucky on the
training homes. Phase 3 (7 homes) is not tested: the central agent is built for exactly 5 batteries.

**Comparison with the paper.** The challenge paper ([Nweye et al. 2023](https://proceedings.mlr.press/v220/nweye23a/nweye23a.pdf))
reports a participant median of 0.907, but that number averages C, G and D on the phase 3 homes with an older CityLearn
version, so it is not comparable with the scores above. I re-ran the paper's rule-based baseline in the same simulator
instead; the agent beats it on all three metrics on both phases.

**What the experiments showed** (full log with every run: [docs/experiments.md](docs/experiments.md))

| Change from the final system | Score | Effect |
|---|---|---|
| Final system (3 seeds) | 0.878 (best 0.872) | reference |
| Remove the residual (agent sets the whole action) | 0.992-1.000 | much worse ([chart](docs/figures/std_ablation.png)) |
| More exploration noise, no learning-rate decay | 0.904 | worse ([chart](docs/figures/noise_decay.png)) |
| Train 3x longer | 0.886 vs 0.881 | worse |
| Less noise or a smaller correction (18-run sweep) | 0.878-0.880 | none; the seed matters more ([chart](docs/figures/sweep1_scores.png)) |
| Add a ramp penalty to the reward (18 paired runs) | 0.878 | none ([chart](docs/figures/ramp_pairs.png)) |
| Give the agent perfect forecasts | 0.879 | none |
| Use Stable-Baselines3's PPO instead of mine | 0.894 vs 0.904 | same range |

<p align="center">
  <img src="docs/figures/std_ablation.png" width="75%" alt="SB3 PPO learning from scratch">
</p>

*Figure 1. Stable-Baselines3 PPO controlling the batteries with no rule-based help, two starting noise levels. The y-axis is the training reward (minus the year's electricity cost + carbon, higher is better). Both curves rise for 100 simulated years, but they end near -65,000, far below the rule-based controller's -54,098 on the same reward. Most of the rise comes from the exploration noise shrinking, not from better decisions: scored without noise, both runs land at 0.99-1.00, the same as no control. This is why the final agent only learns a correction on top of the rule-based controller.*

<p align="center">
  <img src="docs/figures/noise_decay.png" width="75%" alt="Custom PPO: less noise and learning-rate decay">
</p>

*Figure 2. My PPO with the residual design, same reward as Figure 1. The dashed line is the rule-based controller. P2 (blue) explores with more noise and stays about 3,000 below the line, because the random noise itself costs money. P3 (orange) starts with less noise and decays the learning rate to 0, so it trains close to the line and scores 0.881 vs P2's 0.904. P4 (green) is P3 run for 150 years: it peaks around year 107, then drifts down, and scores worse (0.886). So the final recipe uses low noise, decay, and 50 years.*

<p align="center">
  <img src="docs/figures/sweep1_scores.png" width="75%" alt="18-run sweep: score by setting and seed">
</p>

*Figure 3. All 18 sweep runs scored on a full year (lower is better). Left half: correction scale 0.1; right half: 0.2. Within each half, noise goes from more (0.135) to less (0.050). Each marker is one random seed, black bars are the mean of 3 seeds, and the dashed line is the rule-based controller (0.877). The black bars barely move (0.878-0.880), but the seeds spread widely: seed 1 (orange squares) beats the rule-based controller in 5 of 6 settings, seed 0 (blue) never does. The seed matters more than the settings. The best run (0.872) is the final model.*

<p align="center">
  <img src="docs/figures/ramp_pairs.png" width="75%" alt="Ramp penalty: 18 paired runs">
</p>

*Figure 4. Each point is one setting and seed trained twice: without the ramp penalty (x-axis) and with it (y-axis). Points on the dashed diagonal mean no change. Left: score; every point is within 0.003 of the diagonal. Right: grid shape D; points sit slightly below the diagonal (about 0.001 better on average), too small to matter. The penalty targets ramps the rule-based controller creates by following the sun, and the agent's small correction cannot reshape them.*

**Why each result came out the way it did** (my best explanation; the evidence for each is in [docs/experiments.md](docs/experiments.md))

- **Learning from scratch failed (0.992-1.000).** The agent starts with random actions for 5 batteries, and a whole
  year of hourly rewards gives it a very weak signal about which actions helped. SB3's logs show the training reward
  improved mostly because the exploration noise shrank (std 1.0 to 0.53), while the average action stayed near zero,
  which is the same as no control. Starting from the RBC and learning only a correction avoids this.
- **Exploration noise hides the signal.** The improvement the agent can find is small (about $60 a year), and the
  random noise used for exploration costs more than that. Scoring the same trained model three ways shows it:
  zero correction 0.877, the policy's average action 0.904, sampled noisy actions 0.933. Starting with less noise and
  decaying the learning rate to 0 lets the updates settle (KL divergence falls to 0), which is why P3 (0.881) beat P2 (0.904).
- **Training longer made it worse (0.886 vs 0.881).** PPO improves the noisy policy it trains with, but I score the
  noise-free average action. The training reward peaked around year 107 and then drifted, so after that point the
  average action was not getting better even though training continued.
- **Noise level and correction size made no difference; the seed did.** All six settings average 0.878-0.880, a
  smaller spread than between seeds (0.875 to 0.881). The seed sets the starting weights and the noise, and that decides
  which small adjustment the agent settles on. The seed-1 models are also the best on unseen homes, so these are real
  differences between policies, not luck in the scoring.
- **The ramp penalty did nothing (D changed by -0.001).** The ramps come from the RBC following solar: charging when the
  sun comes up, discharging when it sets. The agent can only shift each battery's action by 10-20% of full power, which
  is too little to reshape those ramps, so adding a penalty for them changes nothing it can control.
- **Perfect forecasts did nothing (0.879 vs 0.878).** If knowing the future exactly does not help, then lack of
  information is not what holds the agent back. That is why the forecaster stays a standalone result and was not fed
  into the agent.

**What I think is happening overall:** there is a trade-off in how much the agent is allowed to change. With a large
correction (scale 0.5, SB3 run 6: 0.928) exploration noise makes things worse than the RBC; with a small one (0.1-0.2)
learning is stable but there is little room to improve, and 0.1 and 0.2 score the same. The agent ends up close to the
RBC and finds one real improvement, which is to use more of the battery at night and in the evening peak
(see "Where the gain comes from"). Ideas I did not test: a correction that grows during training, a planner that uses the
forecasts directly (the approach of the challenge winners), and one shared policy per building so it can run on phase 3.

**Where the gain comes from** ([saving by hour](docs/figures/saving_by_hour.png), [battery cycle](docs/figures/battery_cycle.png),
[carbon by hour](docs/figures/carbon_by_hour.png))

- Cost: RBC $6,791 a year, agent $6,731 (no control: about $7,890).
- The agent cycles the batteries more deeply: it uses stored energy at night and in the evening peak, and refills more at
  midday, sometimes from the grid. It saves money in all 12 months.
- Carbon: 3,691 kg vs 3,664 kg CO2 a year (0.7% less); slightly worse in January and December, when night power is cleaner.

<p align="center">
  <img src="docs/figures/saving_by_hour.png" width="75%" alt="Cost saving vs the RBC by hour of day">
</p>

*Figure 5. Money the agent saves compared with the rule-based controller, added up over the whole year for each hour of the day (green = agent cheaper, red = agent more expensive). The agent loses a little from 9 am to 5 pm, when it refills the batteries more (sometimes from the grid), and wins at night and in the evening, especially at 8 pm when prices are high. Net result: about $60 a year cheaper ($6,731 vs $6,791).*

<p align="center">
  <img src="docs/figures/battery_cycle.png" width="75%" alt="Average battery charge by hour: RBC vs agent">
</p>

*Figure 6. Average battery charge (0 = empty, 1 = full) across the 5 homes for each hour of the day, over the year. Both follow the sun: charge in late morning, peak mid-afternoon, empty out overnight. The agent's line (orange) is lower at every hour, down to about 15% before sunrise vs about 22% for the rule-based controller. That means the agent uses stored energy the rule-based controller leaves sitting unused, which is where the night and evening savings in Figure 5 come from.*

**Forecaster** (standalone, `src/forecast.py`; trained on phase 1 homes, tested on phase 2; error in kWh, lower is better)

| Target | Best simple guess | LightGBM | Neural net (MLP) |
|---|---|---|---|
| Load, 1 h ahead | 0.509 | 0.457 | 0.463 |
| Solar, 1 h ahead | 0.166 | 0.071 | 0.072 |
| Solar, 6 h ahead | 0.166 | 0.132 | 0.135 |

Both models beat the simple guesses (persistence and same hour yesterday) at every horizon from 1 to 6 hours, by 10-19%
for load and 21-57% for solar; the two models tie. Full table: [docs/forecast_mae.csv](docs/forecast_mae.csv).

**Limitations:** small gain (about $60 a year) that depends on the seed; one neighborhood and one year of data;
phase 3 not tested; a different CityLearn version from the 2022 challenge.

## How I Got Here (step by step)

Every run, with numbers, is in [docs/experiments.md](docs/experiments.md). The path in short:

1. **Baselines.** No control 1.000, random 1.854, CityLearn's rule-based controller (RBC) 0.877. The RBC is the bar to beat.
2. **PPO from scratch (Stable-Baselines3).** With CityLearn's default reward it learned nothing useful, because that
   reward ignores price and carbon. With my cost + carbon reward it improved cost a little but stayed near no control
   (about 0.99), even after 100 simulated years.
3. **Residual RL.** Instead of replacing the RBC, the agent learns a correction to it. First tries were worse than the
   RBC (0.928, then 0.894); a reward check showed the reward was right and the training was the problem.
4. **My own PPO.** I wrote PPO from scratch so I could see inside it. A test (no noise / average action / random action:
   0.877 / 0.904 / 0.933) showed that exploration noise was drowning out the small correction.
5. **The fix: less noise + learning-rate decay.** 0.904 to 0.881. Training 3x longer made it worse (0.886), so I kept 50 years.
6. **18-run sweep on the cluster** (noise x correction size x seed). Mean 0.878, best 0.872. The random seed mattered
   more than any setting.
7. **Ramp-penalty reward** (to smooth the grid), tested at all 18 settings: no effect.
8. **Unseen homes (phase 2).** Best agent 0.864 vs RBC 0.871, better on all three metrics; it was also the best of all
   18 models there, so the pick was not luck.
9. **Error analysis.** The agent saves about $60 a year by cycling the batteries more deeply: it uses stored energy at
   night and in the evening peak and refills at midday. Carbon is 0.7% lower.
10. **Forecaster.** LightGBM and a neural net predict load and solar 1-6 hours ahead, beating simple guesses by 10-57%.
11. **Perfect-forecast test.** Giving the agent the true future changed nothing (0.879 vs 0.878), so missing information
    is not the bottleneck. The limit is a trade-off: a big correction (0.5) is too noisy to learn, and a small one
    (0.1-0.2) is stable but leaves little room to improve.
12. **Dashboard** deployed to Streamlit Cloud so anyone can compare the controllers week by week.

## Method

What the agent sees and does each hour (the rule it corrects is described in [docs/rbc_reference.md](docs/rbc_reference.md)):

- **Input:** 47 numbers each hour: time of day and year, weather now and forecast, electricity price now and forecast, grid carbon intensity, and each home's demand, solar, battery charge and net grid use (44 from CityLearn; the time features become sine/cosine pairs, giving 47).
- **Output:** 5 numbers each hour, one correction per home battery. Each correction is multiplied by 0.2 and added to the rule-based controller's action for that battery, then clipped to the allowed range (-1 = discharge at full rate, +1 = charge at full rate). So the agent can only nudge the RBC's decision by up to about ±20% of full power. It cannot replace it.
- **Training:** custom PPO (actor-critic), 50 simulated years, with my own reward: −(grid import) × (price / mean price + carbon / mean carbon).
- **Environment:** CityLearn 3.9.3, `citylearn_challenge_2022_phase_1` (training) and `_phase_2` (testing). One central
  agent controls all five batteries, one action per hour.
- **Residual policy:** final action = RBC action + 0.2 × agent output (residual policy learning, Silver et al. 2018).
  The agent's last layer starts near zero, so training starts very close to the RBC (a zero correction reproduces
  the RBC's 0.877 exactly).
- **Custom PPO** (`src/ppo.py`, `src/train_ppo.py`): actor and critic networks (2 × 64, LayerNorm + tanh), learned
  Gaussian exploration noise, generalized advantage estimation, clipped PPO updates with Adam, and a learning rate that
  decays to zero. Settings follow the PPO paper and Stable-Baselines3's defaults; the additions are the residual set-up,
  LayerNorm, low starting noise and learning-rate decay.
- **Selection:** an 18-run sweep (noise × correction size × seed) on the Duke CS cluster; the best run was checked on the
  unseen phase 2 homes, together with all 18 models.

## Repository Layout

| Path | Contents |
|---|---|
| `src/` | environment set-up, rewards, residual wrapper, custom PPO, training, evaluation, forecaster, dashboard |
| `src/check_*.py`, `src/compare_reward.py` | sanity checks cited in docs/experiments.md (default reward, zero correction = RBC, noise test, ramp scale) |
| `src/plot_curves.py`, `src/plot_sweep.py`, `src/plot_ramp_pairs.py` | make the training-curve, sweep and ramp figures in docs/figures/ |
| `src/sweep*.sh` | Slurm job arrays for the three cluster sweeps |
| `docs/` | experiment log, RBC reference, figures, forecaster results |
| `models/` | the trained best model (`best_residual_ppo.pt`) |
| `cluster/` | logs and models from the three cluster sweeps |
| `data/`, `notebooks/`, `videos/` | notes (CityLearn downloads the data itself) |

## Contributions

Solo project. AI tool use is described in [ATTRIBUTION.md](ATTRIBUTION.md).

## References

- K. Nweye et al., "The CityLearn Challenge 2022: Overview, Results, and Lessons Learned," PMLR 220, 2023.
- J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
- T. Silver et al., "Residual Policy Learning," arXiv:1812.06298, 2018.
