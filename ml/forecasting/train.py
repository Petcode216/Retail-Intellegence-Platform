"""
forecasting.train: daily revenue forecasts for the next 7 and 30 calendar days, compared by a
rolling-origin backtest; prediction intervals from backtest errors.

Where it sits:  `python -m ml.forecasting.train` -> run()
                    -> data/processed/transactions_cleaned.parquet (all sales incl. guests)
                    -> daily_series -> backtest(each candidate, weekly origins Jul-Oct 2011)
                    -> select -> interval quantiles -> reports/forecasting_metrics.json + figures
                M9 reuses forecast()/interval_bounds() for the holdout (origin 2011-11-09) and
                the production forecast (origin 2011-12-10).
Inputs:         sales lines -> one revenue number per trading day
Outputs:        per target date: point forecast, lower/upper bounds
Concepts:       rolling-origin (walk-forward) backtest, seasonal naive baseline, exponential
                smoothing (ETS), ARIMA with exogenous calendar regressors, direct multi-horizon
                ML forecasting, WAPE, empirical prediction intervals, structural zeros
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from ml import config, viz
from ml.tracking import start_run

log = logging.getLogger(__name__)
REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / "forecasting_metrics.json"
SEED = 42

HORIZONS = (7, 30)  # calendar days, as in the UI ("7-day", "30-day" forecast)
LAST_FULL_DAY = pd.Timestamp("2011-12-08")  # 2011-12-09 stops at 12:50 (D16)
HOLDOUT_ORIGIN = pd.Timestamp("2011-11-09")  # M9: forecast 2011-11-09 .. 2011-12-08 once
BACKTEST_ORIGINS = pd.date_range("2011-07-03", "2011-10-09", freq="7D")  # 15 weekly origins,
#                                                   every 30-day window ends before the holdout
CLOSED_WEEKDAY = 5  # Saturday: the shop never trades (EDA A)
# Christmas closure seen in the data (last trading day 2010-12-22, reopened 2011-01-04);
# assumed to repeat, so future dates in it are forecast as 0 ("structural zeros").
CLOSURES = (("12-23", "01-03"),)


# ------------------------------------------------------------------------------------------
# Series and calendar
# ------------------------------------------------------------------------------------------


def daily_series(sales: pd.DataFrame, last_day: pd.Timestamp = LAST_FULL_DAY) -> pd.Series:
    """Revenue per trading day (days with sales). Partial last day dropped (D16)."""
    d = sales[sales["InvoiceDate"] < last_day + pd.Timedelta(days=1)]
    return d.groupby(d["InvoiceDate"].dt.normalize())["TotalPrice"].sum().rename("revenue")


def is_closed(dates: pd.DatetimeIndex) -> np.ndarray:
    """True for Saturdays and the recurring Christmas closure."""
    closed = dates.dayofweek == CLOSED_WEEKDAY
    md = dates.strftime("%m-%d")
    for start, end in CLOSURES:  # a period wrapping the new year: md >= start OR md <= end
        closed |= (md >= start) | (md <= end) if start > end else (md >= start) & (md <= end)
    return np.asarray(closed)


def target_dates(origin: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """All calendar days in [origin, origin + horizon). Closed days stay in (forecast = 0)."""
    return pd.date_range(origin, periods=horizon, freq="D")


# ------------------------------------------------------------------------------------------
# Forecasters: f(history before origin, target dates) -> point forecast per date
# ------------------------------------------------------------------------------------------


def f_seasonal_naive(hist: pd.Series, dates: pd.DatetimeIndex, **_) -> np.ndarray:
    """Same weekday, most recent week: 'next Tuesday = last Tuesday'."""
    last_by_dow = hist.groupby(hist.index.dayofweek).last()
    return dates.dayofweek.map(last_by_dow).to_numpy(float)


def f_weekday_mean(hist: pd.Series, dates: pd.DatetimeIndex, weeks: int = 4, **_) -> np.ndarray:
    """Mean of the last `weeks` same-weekday values: less noisy than seasonal naive."""
    recent = hist.groupby(hist.index.dayofweek).apply(lambda s: s.iloc[-weeks:].mean())
    return dates.dayofweek.map(recent).to_numpy(float)


def f_ets(hist: pd.Series, dates: pd.DatetimeIndex, **_) -> np.ndarray:
    """Holt-Winters exponential smoothing on log revenue: damped additive trend + additive
    weekly season with period 6 (six trading days per week). Forecasts are made per trading
    day in order and mapped onto the open target dates."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    open_dates = dates[~is_closed(dates)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(np.log1p(hist.to_numpy()), trend="add", damped_trend=True,
                                   seasonal="add", seasonal_periods=6).fit()
        steps = np.expm1(fit.forecast(len(open_dates)))
    return pd.Series(steps, index=open_dates).reindex(dates).to_numpy(float)


def _dow_exog(dates: pd.DatetimeIndex) -> np.ndarray:
    """Weekday dummies for the 6 trading weekdays (Monday = baseline)."""
    return np.column_stack([(dates.dayofweek == d).astype(float) for d in (1, 2, 3, 4, 6)])


def f_arimax(hist: pd.Series, dates: pd.DatetimeIndex, **_) -> np.ndarray:
    """ARIMA(1,1,1) on log revenue with weekday dummies as exogenous regressors: the weekday
    effect comes from real dates (robust to closure gaps), the ARIMA part tracks the level."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    open_dates = dates[~is_closed(dates)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(np.log1p(hist.to_numpy()), exog=_dow_exog(hist.index), order=(1, 1, 1)).fit(disp=False)
        steps = np.expm1(fit.forecast(len(open_dates), exog=_dow_exog(open_dates)))
    return pd.Series(steps, index=open_dates).reindex(dates).to_numpy(float)


def _direct_features(hist: pd.Series, origin: pd.Timestamp, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Features known AT the origin, for each target date (direct multi-horizon setup)."""
    h = hist[hist.index < origin]
    last8w = h[h.index >= origin - pd.Timedelta(weeks=8)]
    dow_ratio = (last8w.groupby(last8w.index.dayofweek).mean() / last8w.mean()) if len(last8w) else pd.Series(dtype=float)
    return pd.DataFrame({
        "dow": dates.dayofweek,
        "days_ahead": (dates - origin).days,
        "level_6": h.iloc[-6:].mean(),  # last week's average day
        "level_24": h.iloc[-24:].mean(),  # last month's average day
        "momentum": np.log(h.iloc[-6:].mean() / h.iloc[-24:].mean()),  # recent vs month level
        "dow_ratio": dates.dayofweek.map(dow_ratio).to_numpy(float),
    }, index=dates)


def f_lgbm_direct(hist: pd.Series, dates: pd.DatetimeIndex, **_) -> np.ndarray:
    """LightGBM trained on many past (origin, target day) pairs to predict log(revenue /
    monthly level); the forecast is level_24 * exp(prediction). Learns weekday shape,
    momentum and how both decay with the horizon."""
    origins = hist.index[30:]  # need ~a month of history behind each training origin
    X, y = [], []
    for o in origins[::2]:  # every second day: plenty of rows, half the time
        future = hist[(hist.index >= o) & (hist.index < o + pd.Timedelta(days=35))]
        if future.empty:
            continue
        f = _direct_features(hist, o, future.index)
        X.append(f); y.append(np.log(future.to_numpy() / f["level_24"].to_numpy()))
    X, y = pd.concat(X), np.concatenate(y)
    model = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                          subsample=0.8, subsample_freq=1, random_state=SEED, n_jobs=4, verbose=-1).fit(X, y)
    open_dates = dates[~is_closed(dates)]
    origin = dates[0]
    f = _direct_features(hist, origin, open_dates)
    pred = f["level_24"].to_numpy() * np.exp(model.predict(f))
    return pd.Series(pred, index=open_dates).reindex(dates).to_numpy(float)


FORECASTERS = {
    "seasonal_naive": f_seasonal_naive,
    "weekday_mean_4w": f_weekday_mean,
    "ets_damped_log": f_ets,
    "arimax_dow_log": f_arimax,
    "lgbm_direct": f_lgbm_direct,
}


def forecast(name: str, series: pd.Series, origin: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Point forecast for [origin, origin + horizon) using only data before origin.
    Closed days are 0 by construction."""
    hist = series[series.index < origin]
    dates = target_dates(origin, horizon)
    pred = FORECASTERS[name](hist, dates)
    pred = np.where(is_closed(dates), 0.0, np.nan_to_num(pred, nan=0.0))
    return pd.DataFrame({"date": dates, "pred": np.clip(pred, 0, None), "closed": is_closed(dates)})


# ------------------------------------------------------------------------------------------
# Backtest, metrics, intervals
# ------------------------------------------------------------------------------------------


def backtest(name: str, series: pd.Series, origins=BACKTEST_ORIGINS, horizon: int = max(HORIZONS)) -> pd.DataFrame:
    rows = []
    for o in origins:
        fc = forecast(name, series, o, horizon)
        fc["actual"] = fc["date"].map(series).fillna(0.0)  # no sales recorded = 0 revenue
        fc["origin"] = o
        fc["days_ahead"] = (fc["date"] - o).dt.days
        rows.append(fc)
    return pd.concat(rows, ignore_index=True)


def horizon_metrics(bt: pd.DataFrame, horizon: int) -> dict:
    """Errors over open days within the first `horizon` calendar days, pooled over origins.
    WAPE = sum|error| / sum(actual): a percentage that, unlike MAPE, doesn't explode on low days."""
    d = bt[(bt["days_ahead"] < horizon) & ~bt["closed"]]
    err = d["pred"] - d["actual"]
    totals = d.groupby("origin")[["pred", "actual"]].sum()
    return {
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "wape": float(err.abs().sum() / d["actual"].sum()),
        "bias": float(err.sum() / d["actual"].sum()),  # <0 = under-forecast
        "total_abs_pct_error": float(((totals["pred"] - totals["actual"]).abs() / totals["actual"]).mean()),
    }


def interval_quantiles(bt: pd.DataFrame, level: float = 0.80) -> dict:
    """Empirical prediction intervals: quantiles of log(actual / forecast) from the backtest,
    separately for the first week and for later days (errors grow with the horizon)."""
    d = bt[~bt["closed"] & (bt["pred"] > 0) & (bt["actual"] > 0)].copy()
    d["log_ratio"] = np.log(d["actual"] / d["pred"])
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    out = {}
    for bucket, mask in (("days_0_6", d["days_ahead"] < 7), ("days_7_29", d["days_ahead"] >= 7)):
        q = d.loc[mask, "log_ratio"].quantile([lo, hi])
        out[bucket] = (float(q.iloc[0]), float(q.iloc[1]))
    return out


def interval_bounds(fc: pd.DataFrame, q: dict) -> pd.DataFrame:
    """Apply the quantiles multiplicatively: lower = pred * exp(q_lo), upper = pred * exp(q_hi)."""
    days = (fc["date"] - fc["date"].iloc[0]).dt.days
    lo = np.where(days < 7, q["days_0_6"][0], q["days_7_29"][0])
    hi = np.where(days < 7, q["days_0_6"][1], q["days_7_29"][1])
    return fc.assign(lower=fc["pred"] * np.exp(lo), upper=fc["pred"] * np.exp(hi))


# ------------------------------------------------------------------------------------------
# Figures + orchestration
# ------------------------------------------------------------------------------------------


def plot_backtest(series: pd.Series, bt: pd.DataFrame, name: str):
    import matplotlib.pyplot as plt
    viz.apply_style()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    s = series[series.index >= "2011-06-01"]
    ax.plot(s.index, s / 1e3, color=viz.MUTED, linewidth=1, label="Actual daily revenue")
    for o in BACKTEST_ORIGINS[::3]:  # every third origin keeps the plot readable
        d = bt[(bt["origin"] == o) & ~bt["closed"]]
        ax.plot(d["date"], d["pred"] / 1e3, color=viz.BLUE, linewidth=1.6)
    ax.plot([], [], color=viz.BLUE, label=f"{name}: 30-day forecasts from 5 origins")
    ax.set_ylabel("£k per day"); ax.legend(loc="upper left")
    ax.set_title("Backtest: forecasts vs actuals (Jul–Nov 2011)")
    return viz.save(fig, "fc_backtest")


def plot_leaderboard(board: pd.DataFrame, chosen: str):
    import matplotlib.pyplot as plt
    viz.apply_style()
    b = board.sort_values("score", ascending=False)
    colors = [viz.BLUE if n == chosen else viz.MUTED for n in b["name"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, col, title in ((axes[0], "h7_wape", "WAPE, next 7 days"), (axes[1], "h30_wape", "WAPE, next 30 days")):
        ax.barh(b["name"], b[col], color=colors, height=0.65)
        for y, v in enumerate(b[col]):
            ax.annotate(f"{v:.1%}", xy=(v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_title(title); ax.xaxis.set_major_formatter("{x:.0%}"); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return viz.save(fig, "fc_leaderboard")


def load_selected() -> dict:
    return json.loads(REPORT_PATH.read_text())["selected"]


def run() -> dict:
    sales = pd.read_parquet(config.PROCESSED_DIR / "transactions_cleaned.parquet")
    series = daily_series(sales)
    rows, bts = [], {}
    for name in FORECASTERS:
        bt = backtest(name, series)
        bts[name] = bt
        m = {f"h{h}_{k}": v for h in HORIZONS for k, v in horizon_metrics(bt, h).items()}
        # Selection score (D26): mean MAE over the two horizons.
        m["score"] = (m["h7_mae"] + m["h30_mae"]) / 2
        rows.append({"name": name, **m})
        with start_run("forecasting", name, params={"origins": len(BACKTEST_ORIGINS), "first_origin": str(BACKTEST_ORIGINS[0].date()),
                                                    "last_origin": str(BACKTEST_ORIGINS[-1].date())}, tags={"stage": "backtest"}):
            mlflow.log_metrics(m)
    board = pd.DataFrame(rows).sort_values("score")
    chosen = str(board.iloc[0]["name"])
    q = interval_quantiles(bts[chosen])
    figs = [plot_leaderboard(board, chosen), plot_backtest(series, bts[chosen], chosen)]
    report = {
        "series": {"first_day": str(series.index.min().date()), "last_day": str(series.index.max().date()),
                   "trading_days": int(len(series))},
        "backtest_origins": [str(o.date()) for o in BACKTEST_ORIGINS],
        "holdout_origin": str(HOLDOUT_ORIGIN.date()),
        "selected": {"name": chosen, "interval_log_ratio_q10_q90": q},
        "leaderboard": board.round(4).to_dict(orient="records"),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    with start_run("forecasting", f"selected_{chosen}", params={"selected": chosen}, tags={"stage": "selected"}):
        mlflow.log_dict(report, "forecasting_metrics.json")
        for f in figs:
            mlflow.log_artifact(str(f), "figures")
    cols = ["name", "h7_mae", "h7_wape", "h7_bias", "h30_mae", "h30_wape", "h30_bias", "h30_total_abs_pct_error", "score"]
    print(board[cols].round(3).to_string(index=False))
    print("selected", chosen, "interval quantiles", q)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
