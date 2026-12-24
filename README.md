# KO / PEP Pairs Trading: Testing the Claim

A statistical-arbitrage study of Coca-Cola (KO) and PepsiCo (PEP). It started as a z-score pairs strategy that *assumed* the two stocks were cointegrated. This version tests that assumption, fixes the strategy's design, adds trading costs, and evaluates it on data it never saw.

**Result:** the pair is cointegrated only in the window the original analysis happened to use. A correctly built strategy loses money out of sample. A simple cointegration filter would have known not to trade.

## Findings

| | Result |
|---|---|
| Engle-Granger cointegration, 2014–2025 | **p = 0.72**: not cointegrated (Johansen trace 6.8 vs 15.5 critical) |
| Same test on the original 2019–2023 window | p = 0.03: cointegrated (Johansen 16.7 vs 15.5) |
| Rolling 2-year windows passing at 5% | **3.4%** (4 of 119) |
| Rolling hedge ratio β | swings from ~1.0 (2022) to below zero (2025) |
| Mean-reversion half-life | 39 days on 2019–2023, 270 days on 2014–2025 |

![Rolling cointegration p-value and hedge ratio](figures/rolling_cointegration.png)

## Backtest: in-sample vs out-of-sample

Net of 5 bps per unit of notional traded in each leg. Parameters were chosen on 2016–2019 only and frozen.

| Period | Sharpe | CAGR | Max drawdown | Trades | Avg hold | Beta to SPY |
|---|---|---|---|---|---|---|
| In-sample 2016–2019 | 0.40 | 2.0% | −5.7% | 18 | 33 days | −0.02 |
| **Out-of-sample 2020 – Nov 2025** | **−0.51** | **−3.6%** | **−24.1%** | 21 | 42 days | 0.01 |
| Out-of-sample, trade only if formation window is cointegrated | 0.00 | 0.0% | 0.0% | 0 | n/a | n/a |
| Buy & hold SPY, 2020–2025 | 0.79 | 15.3% | −33.7% | n/a | n/a | 1.00 |
| Buy & hold KO, 2020–2025 | 0.48 | 8.0% | −37.0% | n/a | n/a | 0.55 |

Out-of-sample Sharpe under different cost assumptions: −0.46 at 0 bps, −0.51 at 5 bps, −0.56 at 10 bps, −0.66 at 20 bps. **Costs aren't the problem: the spread stopped mean-reverting.**

![Out-of-sample equity curve and z-score with positions](figures/out_of_sample.png)

## What was wrong with the original analysis

The [original notebook](pairs_trading.ipynb), reproduced exactly in `pairs.original_notebook_strategy`, had four issues:

1. **Cointegration was asserted, never tested.** The README called the pair cointegrated. It is, but only on 2019–2023.
2. **No hedge ratio.** It traded the raw price difference `KO − PEP`. PEP is about 3× KO's price, so that spread is mostly PEP's price movement, not the relationship between the two stocks.
3. **The exit rule didn't match the description.** The README says positions close when z returns to 0. The code goes flat as soon as |z| drops below 2, which averages 2.2-day holds and 58× annual turnover.
4. **No costs and no out-of-sample test.** Its Sharpe of 0.66 (2019–2023) falls to 0.28 at 5 bps, and to −0.88 on 2024–2025.

## Method

- **Data:** daily adjusted closes for KO, PEP and SPY, Jan 2014 – Nov 2025 (Yahoo Finance via `yfinance`, cached in `data/`).
- **Cointegration:** Engle-Granger and Johansen trace tests on log prices, on the full sample and on rolling 2-year windows. Half-life comes from an AR(1) fit of the spread.
- **Hedge ratio:** OLS of log KO on log PEP over the **previous** 504 trading days, refit every January (walk-forward). It never sees the year it trades.
- **Signal:** 60-day rolling z-score of `log KO − β·log PEP − α`. Enter at |z| ≥ 2, exit when z crosses 0. Signals execute at the close and earn from the next day.
- **Sizing:** weights 1/(1+|β|) on KO and β/(1+|β|) on PEP, for a gross exposure of 1.
- **Costs:** 5 bps per unit of notional traded per leg. Short borrow (roughly 0.25–0.5%/yr on mega-caps) is ignored, which flatters the strategy.
- **Out-of-sample:** z-window ∈ {20, 40, 60, 90} and entry ∈ {1.5, 2, 2.5} were grid-searched on 2016–2019 (60 / 2.0 won), then evaluated once on 2020–2025.

## Testing

`tests/test_pairs.py` checks the backtest itself rather than the results:

- **Signal rules:** enter at the threshold, exit at zero, go flat on missing data.
- **No look-ahead:** rewriting all prices after a date leaves every earlier position and return unchanged.
- **Hedge ratio uses only prior years:** it matches an independent fit on the previous 504 days.
- **Costs scale with turnover.**
- **The cointegration tests behave:** they detect a synthetic cointegrated pair and reject a random walk.
- **End-to-end sanity check:** the strategy is profitable (Sharpe > 1) on synthetic data that truly mean-reverts, so the negative real-world result comes from the data, not a bug.

## Conclusions and next steps

KO and PEP make an intuitive pair: same sector, same customers, similar business. But economic similarity doesn't imply a stable cointegrating relationship. The pair diverged persistently in 2024–2025, and the strategy kept betting on a reversion that didn't come. The cointegration filter, which says don't trade unless the formation window passes the test, was the only version that didn't lose money. It never traded.

Next steps:

- **Pair selection instead of a fixed pair.** Screen a sector universe (e.g. consumer staples) for cointegration in each formation window, trade only the pairs that pass, and evaluate the whole selection process out of sample.
- **A dynamic hedge ratio** from a Kalman filter instead of yearly OLS.
- **Stop-losses or time stops** for spreads that break, plus explicit borrow costs.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest tests -q                 # 8 tests
jupyter notebook research.ipynb           # full analysis; regenerates figures/
```

| File | |
|---|---|
| `research.ipynb` | the analysis above, with outputs |
| `pairs.py` | cointegration tests, walk-forward backtest, metrics, original strategy |
| `tests/test_pairs.py` | backtest correctness tests |
| `pairs_trading.ipynb` | the original notebook, kept for comparison |
