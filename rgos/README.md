# RGOS - Regime-Gated Online Stacking

An ensemble calibration layer that sits between the analysis agents and the Portfolio Manager, improving decision accuracy through calibrated probabilities, regime-dependent weighting, and correlation-aware consensus.

## Architecture

```
Analysis Agents (Quant, SEC, Earnings, Sentiment)
        ↓ AgentOutput (signal, confidence + direction_prob_raw)
    ┌───────────────────────────────────────────┐
    │              RGOS Pipeline                │
    │                                           │
    │  1. Convert signals → direction_prob_raw  │
    │  2. Calibrate → direction_prob_cal        │
    │  3. Detect regime (vol/trend/liquidity)   │
    │  4. Load regime-specific weights          │
    │  5. Compute correlation + consensus A     │
    │  6. Ensemble forecast (p_ens, mu_ens)     │
    │  7. Apply gates (edge, magnitude, indep)  │
    │  8. PM backward-compat vote check         │
    └───────────────────────────────────────────┘
        ↓ EnsembleResult (final_action, confidence, metadata)
    Portfolio Manager (uses calibrated data for LLM synthesis)
        ↓
    Risk Manager (uses ensemble confidence for sizing)
```

## Data Schema

### `rgos_agent_predictions`
| Column | Type | Description |
|--------|------|-------------|
| date | TEXT | Prediction date (YYYY-MM-DD) |
| symbol | TEXT | Ticker symbol |
| horizon | INT | Forecast horizon in days |
| agent_name | TEXT | Agent identifier |
| direction_prob_raw | REAL | Raw P(return > 0) |
| direction_prob_cal | REAL | Calibrated P(return > 0) |
| expected_return_raw | REAL | Expected return estimate |
| agent_signal_original | TEXT | Original BULLISH/BEARISH/NEUTRAL |
| agent_conf_original | REAL | Original confidence [0,1] |
| regime_id | TEXT | Regime at prediction time |
| calibration_status | TEXT | ok / insufficient_data / error |

### `rgos_realized_outcomes`
| Column | Type | Description |
|--------|------|-------------|
| date | TEXT | Prediction date |
| symbol | TEXT | Ticker |
| horizon | INT | Horizon |
| realized_return | REAL | Actual return over horizon |
| y_label | INT | 1 if return > 0, else 0 |

### `rgos_regime_weights`
| Column | Type | Description |
|--------|------|-------------|
| regime_id | TEXT | Regime identifier |
| horizon | INT | Horizon |
| agent_name | TEXT | Agent |
| weight | REAL | Current weight |

### `rgos_calibration_models`
| Column | Type | Description |
|--------|------|-------------|
| agent_name | TEXT | Agent |
| horizon | INT | Horizon |
| model_blob | BLOB | Pickled sklearn model |
| metrics_json | TEXT | Brier, log loss, reliability |

## Update Schedules

### Daily (every pipeline run)
1. Collect agent predictions, compute `direction_prob_raw`
2. Calibrate → `direction_prob_cal` (using existing fitted model)
3. Detect regime from quant features
4. Load weights for current regime
5. Compute rolling correlations
6. Ensemble forecast + action policy
7. Persist predictions to `rgos_agent_predictions`

### Daily (label maturation)
- For each prediction from `t - horizon` days ago:
  - Compute realized return and `y_label`
  - Update weights via multiplicative update
  - Save to `rgos_realized_outcomes`

### Monthly (or configurable)
- Refit calibrators per agent using last N samples
- Call `rgos.refit_calibrators()` to retrain
- Configurable via `calibration_refit_interval_days` (default: 30)

## How to Retrain Calibrators

```python
from rgos.pipeline import RGOSPipeline
from rgos.config import RGOSConfig
from storage.database import Database
from config import get_settings

settings = get_settings()
db = Database(settings)
db.connect()

rgos = RGOSPipeline(config=RGOSConfig(), db=db)
metrics = rgos.refit_calibrators()
print(metrics)  # Per-agent Brier score, log loss, reliability
```

## How Online Weights Update

When a prediction matures (realized return is known):

```
loss_i = -[y * log(p_i_cal) + (1-y) * log(1 - p_i_cal)]
w_i = w_i * exp(-eta * loss_i)
w_i = max(w_i, min_w)           # floor
w = w / sum(w)                   # normalize
```

Agents with better calibrated predictions accumulate higher weight.
Weights are regime-specific, so an agent that's good in low-vol trending
markets gets higher weight in that regime.

## Configuration

All parameters in `RGOSConfig` with defaults:

| Parameter | Default | Description |
|-----------|---------|-------------|
| horizon_days | 5 | Forecast horizon |
| eta | 0.25 | Weight learning rate |
| min_w | 0.02 | Weight floor per agent |
| corr_window | 60 | Rolling correlation window |
| shrinkage_lambda | 0.5 | Correlation shrinkage |
| p_buy | 0.55 | Edge gate: buy threshold |
| p_sell | 0.45 | Edge gate: sell threshold |
| mu_min | 0.002 | Magnitude gate threshold |
| A_min | 0.8 | Independence gate threshold |
| A_target | 1.0 | Consensus target for scaling |
| vote_buy | 0.60 | PM compat: buy vote threshold |
| vote_sell | 0.40 | PM compat: sell vote threshold |
| logit_clip | 4.0 | Logit clipping bound |
| k_expected_return | 2.0 | E[r] scaling constant |
| calibration_min_samples | 30 | Min samples to fit calibrator |
| calibration_refit_interval_days | 30 | Refit frequency |

## Running

```bash
# Example (single-day demo)
python -m rgos.example

# Backtest
python -m rgos.backtest --days 200 --symbols AAPL MSFT

# Tests
pytest tests/test_rgos.py -v
```

## Assumptions

- Direction probability conversion: `buy → 0.5 + 0.5*c`, `sell → 0.5 - 0.5*c`, `hold → 0.5`
- Expected return approximation: `(p - 0.5) * k * vol_daily * sqrt(horizon)` with `k=2.0`
- Regime detection is purely deterministic from quant features (no LLM)
- Correlation shrinkage uses simple lambda blend toward identity
- All existing agent inputs/outputs are preserved; RGOS fields are additive
- Risk Manager remains fully deterministic; only receives `final_confidence` as input
