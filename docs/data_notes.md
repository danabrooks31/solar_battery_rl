# Data notes

Dataset: `citylearn_challenge_2022_phase_1` (CityLearn 3.9.3)

## Dataset
- 5 single-family homes in Fontana, CA, each with rooftop solar and one battery (the only thing the agent controls).
- Hourly data for one year: 8,760 hours, so 8,759 control steps per episode.
- CityLearn downloads it by name on first use and caches it at
  `~/Library/Caches/citylearn/v3.9.3/datasets/` (macOS). No manual download needed.

## Electricity prices (time-of-use tariff)
- Units are USD/kWh (California utility tariff). CityLearn labels cost KPIs "EUR", but the values are dollars.
- Price levels (hours per year): $0.21 (4,617), $0.22 (2,318), $0.50 (1,215), $0.54 (440), $0.40 (170).
- Peak window: hours 16 to 20 every day (1,825 h = 5 h x 365), about 4 to 9 pm.
- Peak is ~2.4x off-peak, so each kWh shifted out of the peak saves ~$0.29 minus battery losses.
- `pricing.csv` also has `electricity_pricing_predicted_1/2/3`, price forecasts the agent can observe.

## Metrics
- C = `cost_total`, G = `carbon_emissions_total`, both from `env.evaluate()` at district level.
- D = mean(`ramping_average`, `monthly_one_minus_load_factor_average`), following the 2022 challenge definition.
- All normalized to no battery control = 1.0. Score = (C + G) / 2.
- `env.scorecard()` is NOT used for comparisons: in 3.9.3 its "business as usual" reference is a default
  rule-based controller (not no-control), so it does not match the paper's metrics.

## Baselines (phase_1)
| Policy | C | G | D | Score |
| --- | --- | --- | --- | --- |
| No control | 1.000 | 1.000 | 1.000 | 1.000 |
| Random (seed 0) | <C> | <G> | <D> | <score> |
| Rule-based (RBCBasicPolicy) | 0.861 | 0.893 | 1.045 | 0.877 |

## Grid impact finding
- The rule-based controller cuts cost 14% and carbon 11% but makes grid demand ~4.5% spikier (D = 1.045),
  likely from abrupt charge/discharge switching around the 4 to 9 pm peak.
- The 2022 paper also found D the hardest KPI to improve (participant median 0.996).
- Hypothesis to test: an RL agent with a peak-penalty reward can cut cost AND keep D below 1.0.