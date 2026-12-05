# Data notes (citylearn_challenge_2022_phase_1)
- Location: Fontana, CA; 5 homes; hourly, 8,760 steps (1 year).
- Prices are USD/kWh (California utility tariff; CityLearn labels them EUR).
- Price levels (hours/year): 0.21 (4,617), 0.22 (2,318), 0.50 (1,215), 0.54 (440), 0.40 (170).
- Peak window: hours 16-20 every day (1,825 h = 5 h x 365). Peak/off-peak ratio ~2.4x.
- Dataset path: ~/Library/Caches/citylearn/v3.9.3/datasets/ (downloaded by CityLearn on first use).

## Baselines (phase_1, CityLearn 3.9.3)
| No control | 1.000 | 1.000 | 1.000 | 1.000 |
| Random | 1.811 | 1.874 | | 1.843 |
| Rule-based (CityLearn RBCBasicPolicy) | 0.861 | 0.893 | | 0.877 |