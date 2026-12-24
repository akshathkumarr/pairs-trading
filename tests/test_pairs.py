"""Backtest correctness tests: signal logic, no look-ahead, cost accounting.

    python -m pytest tests -q
"""
import numpy as np
import pandas as pd
import pytest

import pairs


def synthetic_prices(n=1500, seed=0, coint=True):
    """Two log-price series. With coint=True, KO = 0.8 * PEP + stationary AR(1) noise."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2014-01-01", periods=n)
    pep = np.cumsum(rng.normal(0, 0.01, n)) + np.log(100)
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = (0.95 if coint else 1.0) * noise[t - 1] + rng.normal(0, 0.01)
    ko = 0.8 * pep + noise + 0.5
    spy = np.cumsum(rng.normal(0.0003, 0.01, n)) + np.log(300)
    return pd.DataFrame({"KO": np.exp(ko), "PEP": np.exp(pep), "SPY": np.exp(spy)}, index=idx)


def test_positions_enter_at_threshold_and_exit_at_zero():
    z = pd.Series([0, 1, 2.1, 1.5, 0.5, -0.1, -2.5, -1, 0.2, 0])
    pos = pairs.positions_from_z(z, entry=2.0).tolist()
    #               0  1   2.1  1.5  0.5 -0.1 -2.5  -1  0.2  0
    assert pos == [0, 0, -1, -1, -1, 0, 1, 1, 0, 0]


def test_nan_z_forces_flat():
    z = pd.Series([2.5, np.nan, 1.0])
    assert pairs.positions_from_z(z, 2.0).tolist() == [-1, 0, 0]


def test_cointegration_tests_detect_synthetic_pair():
    px = synthetic_prices(coint=True)
    lp = np.log(px[["KO", "PEP"]])
    eg = pairs.engle_granger(lp["KO"], lp["PEP"])
    assert eg["pvalue"] < 0.01
    assert eg["beta"] == pytest.approx(0.8, abs=0.05)
    assert pairs.johansen(lp)["cointegrated_5pct"]
    assert 5 < pairs.half_life(lp["KO"] - eg["beta"] * lp["PEP"] - eg["alpha"]) < 30


def test_random_walk_pair_is_not_cointegrated():
    px = synthetic_prices(coint=False, seed=3)
    lp = np.log(px[["KO", "PEP"]])
    assert pairs.engle_granger(lp["KO"], lp["PEP"])["pvalue"] > 0.05


def test_no_lookahead_future_prices_do_not_change_past():
    """Rewriting everything after a cut-off date must leave every earlier
    position and return identical."""
    px = synthetic_prices()
    cut = px.index[1200]
    shocked = px.copy()
    shocked.loc[shocked.index > cut, ["KO", "PEP"]] *= np.linspace(1, 3, (shocked.index > cut).sum())[:, None]
    p = pairs.Params(z_window=40, entry=2.0, cost_bps=5)
    a = pairs.backtest(px, "2016-01-01", str(px.index[-1].date()), p)
    b = pairs.backtest(shocked, "2016-01-01", str(px.index[-1].date()), p)
    assert a.position.loc[:cut].equals(b.position.loc[:cut])
    pd.testing.assert_series_equal(a.returns.loc[:cut], b.returns.loc[:cut])


def test_hedge_ratio_uses_only_prior_years():
    px = synthetic_prices()
    res = pairs.backtest(px, "2016-01-01", "2018-12-31", pairs.Params())
    lp = np.log(px[["KO", "PEP"]])
    first_2017 = lp.index.get_loc(lp.loc["2017"].index[0])
    formation = lp.iloc[first_2017 - 504:first_2017]
    expected = pairs.engle_granger(formation["KO"], formation["PEP"])["beta"]
    assert res.hedge.loc[2017, "beta"] == pytest.approx(expected)


def test_costs_scale_with_turnover():
    px = synthetic_prices()
    free = pairs.backtest(px, "2016-01-01", "2019-12-31", pairs.Params(cost_bps=0))
    paid = pairs.backtest(px, "2016-01-01", "2019-12-31", pairs.Params(cost_bps=10))
    drag = (free.returns - paid.returns).sum()
    target_changes = free.position.diff().abs().fillna(free.position.abs()).sum()
    assert drag > 0
    assert free.stats["trades"] > 0
    # each round trip (enter + exit) trades at least one unit of gross notional
    assert drag >= 10 / 1e4 * target_changes * 0.99 * 0.5


def test_strategy_makes_money_on_a_truly_cointegrated_pair():
    """Sanity check of the whole pipeline: on synthetic data that really does
    mean-revert, the strategy should be profitable after costs."""
    px = synthetic_prices(n=2000, seed=1)
    res = pairs.backtest(px, "2016-01-01", str(px.index[-1].date()), pairs.Params(z_window=40, cost_bps=5))
    assert res.stats["sharpe"] > 1.0
    assert abs(res.stats["beta_to_spy"]) < 0.2
