# Sales forecast: 7 and 30 days (M8)

> Code: `ml/forecasting/train.py` · Run: `uv run python -m ml.forecasting.train` · Numbers: `reports/forecasting_metrics.json` · MLflow experiment `forecasting`
> Series: revenue per trading day, all clean sales incl. guests, 2010-12-01 → 2011-12-08 (304 trading days; partial 2011-12-09 dropped, D16). Backtest: 15 weekly origins 2011-07-03 → 2011-10-09, each forecasting the next 30 calendar days. Holdout for M9: origin 2011-11-09. Decisions: D9, D26.

## Result
**Selected: ARIMA(1,1,1) on log revenue with weekday dummies** (`arimax_dow_log`).

| Model | WAPE, 7 days | WAPE, 30 days | Bias, 30 days | 30-day total error |
|---|---|---|---|---|
| Seasonal naive (last week) | 38.8% | 41.3% | −7.2% | 15.8% |
| LightGBM, direct multi-horizon | 36.2% | 36.2% | −16.6% | 19.1% |
| Same-weekday mean, 4 weeks | 35.0% | 34.8% | −12.9% | **13.0%** |
| ETS (damped trend, weekly season) | 33.1% | 35.0% | −18.1% | 16.6% |
| **ARIMAX + weekday dummies (selected)** | **32.5%** | **32.3%** | −14.5% | 15.6% |

WAPE = total absolute daily error / total actual revenue (robust where MAPE explodes on low days). Selection: lowest mean MAE over the two horizons (£10.5k vs £13.2k per day for seasonal naive).

## Reading
- **Daily revenue is lumpy:** single wholesale orders of £10k+ make any one day hard to call; ~32% daily error is the practical floor here. The **30-day total** is far more reliable (~16% error), and that's what budgeting uses.
- **Every model under-forecasts** (bias −7% to −18%): Jul–Nov is a steady climb into the Q4 surge, and there is no previous November to learn from (EDA A, D9). Expect the Nov–Dec holdout in M9 to under-forecast too.
- **Simple statistics beat ML:** with 304 points, the direct LightGBM couldn't learn more than an ARIMA with a weekday effect.
- **Calendar handling:** Saturdays and the Christmas closure (Dec 23 – Jan 3, seen last year) are forecast as exactly 0 (structural zeros), so the production 30-day forecast from 2011-12-10 doesn't predict sales on closed days.

## Prediction intervals (80%)
From backtest errors of the selected model, as multipliers on the point forecast: first week × [0.64, 1.88], days 8–30 × [0.71, 2.05]. They are skewed upward because errors are (spiky orders above, under-forecast bias). Coverage is checked on the M9 holdout.

## Figures
![Leaderboard](figures/fc_leaderboard.png)
![Backtest](figures/fc_backtest.png)
