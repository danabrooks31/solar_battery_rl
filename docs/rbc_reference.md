# Reference: the rule-based controller (RBC) baseline

Every result in this project is compared with CityLearn's built-in rule-based controller,
`citylearn.agents.baseline.RBCBasicPolicy`, created with its defaults (`RBCBasicPolicy(env)`)
in `src/baselines.py`, `src/residual.py` and `src/simulate.py`. It scores **0.877** on phase 1
(C 0.861, G 0.893, D 1.045) and **0.871** on phase 2. The residual agent adds a learned correction
on top of this controller's battery action: final action = RBC action + scale x correction.

## What the rule does (battery only)

With default settings, `RBCBasicPolicy` uses its **self-consumption** battery rule
(`basic_storage_policy = "self_consumption"`):

1. **Solar surplus** (the home's solar exceeds its own use by more than 0.05 kW) and the battery is below 90%:
   **charge**, at the rate that absorbs the surplus.
2. Otherwise, **the home is importing grid power** (more than 0.05 kW) and the battery is above 20%:
   **discharge**, at the rate that covers that import.
3. Otherwise: do nothing.

Rates are fractions of each battery's nominal power, capped so the battery is meant to stay between the 20% floor
and the 90% ceiling. The rule never looks at price or carbon for the battery.
Its price thresholds (cheap <= 0.0765, expensive >= 0.1078) apply only to EV charging and deferrable
appliances, which the 2022 datasets do not have.

Checked by running it (phase 1, first 4 weeks, Building 1): the battery action follows solar minus load
(correlation 0.60) much more than price (0.28): it charges at hours 10-16 and discharges at hours 18-2.

**It is meant to charge only from solar, but not all of its charging is solar.** Over a full year on all 5 homes
it stored 6,648 kWh, and 1,349 kWh of that (20%) was charged in hours when the home was still buying from the grid,
so that energy came from the grid. All of it happened in daytime (9 am to 7 pm, most at 10 am and 2-4 pm), never at
night. Likely reason (not verified): the rule decides from the surplus it observes, which can differ from the surplus
in the hour the action runs (for example when clouds pass). For the same kind of reason the charge sometimes dips
slightly below the 20% floor (lowest about 16-17%).

## Source code (CityLearn 3.9.3, `citylearn/agents/_baseline_engine.py`)

Copyright (c) the CityLearn authors, MIT License. Excerpt, unchanged, for reference.

Default limits (in `_OperationalBaselinePolicy.__init__`) and the self-consumption defaults:

```python
self.storage_min_soc: float = float(hyper.get("storage_min_soc", 0.20))
self.storage_max_soc: float = float(hyper.get("storage_max_soc", 0.90))

NORMAL_DEFAULTS = {
    "storage_charge_rate": 1.0,
    "storage_discharge_rate": 1.0,
    "pv_surplus_threshold_kw": 0.05,
    "normal_storage_discharge_import_threshold_kw": 0.05,
    "ev_service_soc_tolerance": EV_CHARGE_STOP_SOC_TOLERANCE,
}
```

`RBCBasicPolicy._compute_storage_action` hands the battery decision to the self-consumption rule:

```python
if getattr(self, "basic_storage_policy", "price_only") == "self_consumption":
    return NormalPolicy._compute_storage_action(
        self, agent_idx, obs, obs_map, action_name, bounds
    )
```

`NormalPolicy._compute_storage_action`, the rule itself:

```python
def _compute_storage_action(
    self,
    agent_idx: int,
    obs: np.ndarray,
    obs_map: Dict[str, int],
    action_name: str,
    bounds: Sequence[float],
) -> float:
    del action_name
    soc = self._get_storage_soc(obs, obs_map)
    min_soc, max_soc = self._storage_strategy_limits(obs, obs_map)
    surplus = self._budget_value(
        agent_idx, "local_surplus_kw", self._pv_surplus_kw(obs, obs_map)
    )
    import_power = self._budget_value(
        agent_idx, "local_import_kw", self._get_import_power(obs, obs_map)
    )
    low, high = bounds

    if surplus > self.pv_surplus_threshold_kw and soc < max_soc:
        charge_rate = self._storage_power_limited_charge_rate(
            agent_idx,
            surplus,
            self.storage_charge_rate,
            obs=obs,
            obs_map=obs_map,
            target_soc=max_soc,
        )
        return self._clip_storage_action(charge_rate, obs, obs_map, bounds)
    if import_power > self.normal_storage_discharge_import_threshold_kw and soc > min_soc:
        discharge_rate = self._storage_power_limited_discharge_rate(
            agent_idx,
            import_power,
            self.storage_discharge_rate,
            obs=obs,
            obs_map=obs_map,
            reserve_soc=min_soc,
        )
        return self._clip_storage_action(-discharge_rate, obs, obs_map, bounds)
    return float(np.clip(0.0, low, high))
```

How the charge rate is limited (`_storage_power_limited_charge_rate`; discharge is the mirror image,
with the 20% reserve instead of the 90% target):

```python
rate = min(requested_rate, max(0.0, available_power_kw) / storage_info.nominal_power)
...
room_kwh = max(0.0, float(target_soc) - soc) * storage_info.capacity
rate = min(rate, room_kwh / max(self.step_hours * storage_info.nominal_power, 1.0e-6))
```

## Why this matters for the results

- The RBC keeps the battery between 20% and 90%. Overnight it stops near the 20% floor, which is the unused
  22-27% buffer seen in `docs/figures/battery_cycle.png`. The agent's correction lets it go below that (about 15%).
- The RBC never charges at night and charges mostly from solar (about 80%). The agent buys more grid power at
  midday than the RBC does (error analysis): it learned to do this to have more stored for the evening peak.
- Because the rule follows solar and household demand rather than price, there is room for a learned correction
  to add price and carbon awareness, which is what the residual agent does (about $60 a year).