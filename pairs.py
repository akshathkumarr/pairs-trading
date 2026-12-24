"""
KO / PEP pairs trading: cointegration tests and a walk-forward backtest.

Conventions (all chosen to avoid look-ahead):
  * The spread is in log prices: s_t = log KO_t - beta * log PEP_t - alpha.
  * alpha and beta come from OLS on the *previous* two years only, and are
    re-estimated once a year (walk-forward). They never see the year they trade.
  * The z-score uses a trailing rolling mean/std of the spread (window W).
  * A signal computed at the close of day t is traded at that close, so it
    earns returns from day t+1 onward (positions are shifted by one day).
  * Entry when |z| >= entry, exit when z crosses back through 0.
  * Long the spread = long $w_ko of KO, short $w_pep of PEP, with
    w_ko = 1 / (1 + |beta|), w_pep = beta / (1 + |beta|), so gross exposure is 1.
  * Costs: `cost_bps` per unit of notional traded, on every change in either leg.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data" / "prices.csv"
TRADING_DAYS = 252


def load_prices(start: str = "2014-01-01", end: str = "2025-12-01") -> pd.DataFrame:
    """Adjusted daily closes for KO, PEP and SPY. Cached in data/prices.csv."""
    if not DATA.exists():
        import yfinance as yf

        DATA.parent.mkdir(exist_ok=True)
        df = yf.download(["KO", "PEP", "SPY"], start=start, end=end, auto_adjust=True, progress=False)["Close"]
        df.to_csv(DATA)
    df = pd.read_csv(DATA, index_col=0, parse_dates=True)
    return df[["KO", "PEP", "SPY"]].dropna()


# ── Statistics ──────────────────────────────────────────────────────────────

def engle_granger(y: pd.Series, x: pd.Series) -> dict:
    """Engle-Granger cointegration test of y on x (log prices), plus the OLS fit."""
    import statsmodels.api as sm
    from statsmodels.tsa.stattools import coint

    tstat, pvalue, _ = coint(y, x)
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    return {"pvalue": float(pvalue), "tstat": float(tstat),
            "alpha": float(fit.params.iloc[0]), "beta": float(fit.params.iloc[1])}


def johansen(logp: pd.DataFrame) -> dict:
    """Johansen trace test (constant term, 1 lag). Cointegrated at 5% if trace > crit."""
    import warnings

    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = coint_johansen(logp, det_order=0, k_ar_diff=1)
    return {"trace_r0": float(res.lr1[0]), "crit95_r0": float(res.cvt[0, 1]),
            "cointegrated_5pct": bool(res.lr1[0] > res.cvt[0, 1])}


def half_life(spread: pd.Series) -> float:
    """Mean-reversion half-life in days from an AR(1) fit: ds_t = a + b*s_{t-1}."""
    import statsmodels.api as sm

    s = spread.dropna()
    ds = s.diff().dropna()
    b = sm.OLS(ds, sm.add_constant(s.shift(1).dropna())).fit().params.iloc[1]
    return float(-np.log(2) / b) if b < 0 else float("inf")


def rolling_cointegration(logp: pd.DataFrame, window: int = 2 * TRADING_DAYS, step: int = 21) -> pd.DataFrame:
    """Engle-Granger p-value and hedge ratio on a rolling window (sampled monthly)."""
    rows = []
    for end in range(window, len(logp) + 1, step):
        w = logp.iloc[end - window:end]
        r = engle_granger(w["KO"], w["PEP"])
        rows.append({"date": w.index[-1], "pvalue": r["pvalue"], "beta": r["beta"]})
    return pd.DataFrame(rows).set_index("date")


# ── Backtest ────────────────────────────────────────────────────────────────

@dataclass
class Params:
    z_window: int = 60
    entry: float = 2.0
    formation_days: int = 2 * TRADING_DAYS
    cost_bps: float = 5.0
    require_coint: bool = False   # only trade years whose formation window passes EG at 5%


@dataclass
class Result:
    returns: pd.Series                      # daily net strategy returns
    gross: pd.Series                        # before costs
    position: pd.Series                     # +1 long spread, -1 short spread, 0 flat
    z: pd.Series
    hedge: pd.DataFrame                     # per-year alpha, beta, formation EG p-value
    params: Params
    stats: dict = field(default_factory=dict)


def positions_from_z(z: pd.Series, entry: float) -> pd.Series:
    """Stateful signal: enter at |z| >= entry, hold until z crosses 0."""
    pos = np.zeros(len(z))
    state = 0
    for i, v in enumerate(z.to_numpy()):
        if np.isnan(v):
            state = 0
        elif state == 0:
            if v >= entry:
                state = -1          # spread rich: short KO, long PEP
            elif v <= -entry:
                state = 1           # spread cheap: long KO, short PEP
        elif state == 1 and v >= 0:
            state = 0
        elif state == -1 and v <= 0:
            state = 0
        pos[i] = state
    return pd.Series(pos, index=z.index)


def backtest(prices: pd.DataFrame, start: str, end: str, p: Params = Params()) -> Result:
    logp = np.log(prices[["KO", "PEP"]])
    rets = prices[["KO", "PEP"]].pct_change()
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)

    z_parts, w_parts, hedge_rows = [], [], []
    for year in years:
        trade = logp.loc[str(year)].loc[start:end]
        if trade.empty:
            continue
        first = logp.index.get_loc(trade.index[0])
        formation = logp.iloc[max(0, first - p.formation_days):first]
        eg = engle_granger(formation["KO"], formation["PEP"])
        hedge_rows.append({"year": year, **eg})

        # Spread with this year's fixed hedge ratio, over formation + trading
        # period so the rolling z-score has history on the first trading day.
        hist = logp.iloc[max(0, first - p.formation_days):first + len(trade)]
        spread = hist["KO"] - eg["beta"] * hist["PEP"] - eg["alpha"]
        mu = spread.rolling(p.z_window).mean()
        sd = spread.rolling(p.z_window).std()
        z = ((spread - mu) / sd).loc[trade.index]
        if p.require_coint and eg["pvalue"] >= 0.05:
            z = z * np.nan  # sit out years where the pair fails the test

        b = eg["beta"]
        w_parts.append(pd.DataFrame({"w_ko": 1 / (1 + abs(b)), "w_pep": -b / (1 + abs(b))}, index=trade.index))
        z_parts.append(z)

    z = pd.concat(z_parts)
    weights = pd.concat(w_parts)
    # A position opened in one year is closed at the year boundary before the
    # hedge ratio changes (z is recomputed with the new beta from day one).
    pos = positions_from_z(z, p.entry)

    held = pos.shift(1).fillna(0)                       # trade at close t, earn from t+1
    leg = weights.mul(held, axis=0)                     # dollar weight per leg
    r = rets.loc[leg.index]
    gross = (leg["w_ko"] * r["KO"] + leg["w_pep"] * r["PEP"]).fillna(0)

    target = weights.mul(pos, axis=0)
    turnover = target.diff().abs().sum(axis=1)
    turnover.iloc[0] = target.iloc[0].abs().sum()
    costs = turnover.shift(1).fillna(0) * p.cost_bps / 1e4  # charged when the trade executes
    net = gross - costs

    res = Result(net, gross, pos, z, pd.DataFrame(hedge_rows).set_index("year"), p)
    res.stats = performance(net, pos, prices["SPY"].pct_change().loc[net.index], turnover)
    return res


def performance(returns: pd.Series, position: pd.Series, market: pd.Series | None = None,
                turnover: pd.Series | None = None) -> dict:
    r = returns.fillna(0)
    equity = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    vol = r.std() * np.sqrt(TRADING_DAYS)
    dd = (equity / equity.cummax() - 1).min()
    entries = int(((position != 0) & (position.shift(1).fillna(0) == 0)).sum())
    in_mkt = float((position != 0).mean())
    out = {
        "total_return": float(equity.iloc[-1] - 1),
        "cagr": float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0,
        "ann_vol": float(vol),
        "sharpe": float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else 0.0,
        "max_drawdown": float(dd),
        "trades": entries,
        "time_in_market": in_mkt,
        "avg_holding_days": float((position != 0).sum() / entries) if entries else 0.0,
    }
    if market is not None:
        m = market.fillna(0)
        out["beta_to_spy"] = float(np.cov(r, m)[0, 1] / m.var()) if m.var() > 0 else 0.0
        out["corr_to_spy"] = float(np.corrcoef(r, m)[0, 1]) if r.std() > 0 and m.std() > 0 else 0.0
    if turnover is not None:
        out["annual_turnover"] = float(turnover.sum() / years) if years > 0 else 0.0
    return out


def original_notebook_strategy(prices: pd.DataFrame, start: str = "2019-01-01", end: str = "2023-12-31",
                               cost_bps: float = 0.0) -> Result:
    """The original notebook, reproduced: raw price difference KO - PEP (no
    hedge ratio), 30-day z-score, position held only while |z| > 2 (it goes
    flat as soon as |z| drops below 2, not at 0), returns = KO_ret - PEP_ret."""
    d = prices.loc[start:end, ["KO", "PEP"]].copy()
    spread = d["KO"] - d["PEP"]
    z = (spread - spread.rolling(30).mean()) / spread.rolling(30).std()
    signal = pd.Series(np.where(z > 2, -1, np.where(z < -2, 1, 0)), index=d.index)
    held = signal.shift(1).fillna(0)
    rets = d.pct_change()
    gross = (held * (rets["KO"] - rets["PEP"])).fillna(0)
    turnover = (signal.diff().abs() * 2).fillna(0)          # both legs, $1 each
    net = gross - turnover.shift(1).fillna(0) * cost_bps / 1e4
    res = Result(net, gross, signal, z, pd.DataFrame(), Params(z_window=30, cost_bps=cost_bps))
    res.stats = performance(net, signal, prices["SPY"].pct_change().loc[net.index], turnover)
    return res


def grid_search(prices: pd.DataFrame, start: str, end: str, windows=(20, 40, 60, 90),
                entries=(1.5, 2.0, 2.5), cost_bps: float = 5.0) -> pd.DataFrame:
    rows = []
    for w in windows:
        for e in entries:
            s = backtest(prices, start, end, Params(z_window=w, entry=e, cost_bps=cost_bps)).stats
            rows.append({"z_window": w, "entry": e, **s})
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False)
