"""
test_forecasting: calendar rules, baseline behavior, no-peeking guarantee, metric and interval
arithmetic for the revenue forecaster.

Where it sits:  `uv run pytest` -> THIS -> ml.forecasting.train
Inputs:         synthetic daily series with a known weekly pattern
Outputs:        pass/fail
Concepts:       structural zeros, walk-forward leakage test, WAPE, multiplicative intervals
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.forecasting.train import (f_seasonal_naive, forecast, horizon_metrics, interval_bounds,
                                  is_closed, target_dates)


def weekly_series(start="2011-03-01", end="2011-06-30") -> pd.Series:
    """Trading days only (no Saturdays); revenue = 100 * (weekday + 1)."""
    days = pd.date_range(start, end, freq="D")
    days = days[days.dayofweek != 5]
    return pd.Series(100.0 * (days.dayofweek + 1), index=days)


def test_saturdays_and_christmas_closure_are_closed():
    d = pd.DatetimeIndex(["2011-12-10", "2011-12-23", "2012-01-01", "2012-01-03", "2012-01-04", "2011-12-12"])
    assert is_closed(d).tolist() == [True, True, True, True, False, False]


def test_target_dates_cover_calendar_days():
    d = target_dates(pd.Timestamp("2011-07-03"), 7)
    assert len(d) == 7 and d[0] == pd.Timestamp("2011-07-03")


def test_seasonal_naive_repeats_last_week():
    s = weekly_series()
    dates = pd.date_range("2011-07-04", periods=3, freq="D")  # Mon, Tue, Wed
    np.testing.assert_allclose(f_seasonal_naive(s, dates), [100, 200, 300])


def test_forecast_uses_only_history_before_origin_and_zeros_closed_days():
    s = weekly_series()
    origin = pd.Timestamp("2011-06-01")
    base = forecast("weekday_mean_4w", s, origin, 14)
    tampered = s.copy()
    tampered[tampered.index >= origin] *= 1000  # change the future
    after = forecast("weekday_mean_4w", tampered, origin, 14)
    pd.testing.assert_frame_equal(base, after)  # forecast unchanged: no peeking
    assert (base.loc[base["closed"], "pred"] == 0).all()


@pytest.mark.parametrize("name", ["ets_damped_log", "arimax_dow_log", "lgbm_direct"])
def test_model_forecasts_are_finite_and_nonnegative(name):
    s = weekly_series("2011-01-04", "2011-06-30")
    fc = forecast(name, s, pd.Timestamp("2011-07-01"), 30)
    assert len(fc) == 30 and np.isfinite(fc["pred"]).all() and (fc["pred"] >= 0).all()


def test_horizon_metrics_wape_and_bias():
    bt = pd.DataFrame({"origin": [0, 0, 0], "days_ahead": [0, 1, 2], "closed": [False, False, True],
                       "pred": [90.0, 110.0, 0.0], "actual": [100.0, 100.0, 0.0]})
    m = horizon_metrics(bt, 7)
    assert m["wape"] == pytest.approx(20 / 200) and m["bias"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(10.0)  # the closed day is ignored


def test_interval_bounds_are_multiplicative_and_switch_after_a_week():
    fc = pd.DataFrame({"date": pd.date_range("2011-07-01", periods=10), "pred": 100.0})
    q = {"days_0_6": (-0.1, 0.1), "days_7_29": (-0.5, 0.5)}
    out = interval_bounds(fc, q)
    assert out["lower"].iloc[0] == pytest.approx(100 * np.exp(-0.1))
    assert out["upper"].iloc[9] == pytest.approx(100 * np.exp(0.5))
