# Pairs Trading Algorithm: Performance Analysis

An implementation and evaluation of a market-neutral statistical arbitrage strategy using two cointegrated equities (**Coca-Cola / KO** and **PepsiCo / PEP**).

---

## 1. Core Methodology

The algorithm relies on the mathematical property of **cointegration**, meaning that while the individual stock prices may fluctuate independently in the short term, their spread (the difference between their prices) fluctuates around a constant mean over the long term. 

The trading framework operates as follows:

1. **Calculating the Spread:** The algorithm continuously monitors the price difference between KO and PEP.
2. **Establishing the Baseline:** Using a rolling window, it calculates the **rolling mean** and **rolling standard deviation** of the spread.
3. **Generating the Z-Score:** The current spread is converted into a **Z-score** using the formula:
   $$\text{Z-score} = \frac{\text{Current Spread} - \text{Rolling Mean}}{\text{Rolling Standard Deviation}}$$
   This score quantifies exactly how many standard deviations away from the historical mean the current spread is.
4. **Generating Trade Signals:** * When the Z-score crosses a pre-defined threshold (e.g., $+2$ or $-2$), it indicates that the spread has widened significantly and is highly likely to revert to its mean.
   * **Execution:** Instead of using options or other derivatives, the strategy executes a direct equity trade by **going long on the undervalued stock and shorting the overvalued stock**. 
   * **Exit:** The positions are closed out when the Z-score returns to zero (mean reversion).

---

## 2. Benchmark Comparison

To rigorously evaluate the strategy's performance, its returns were compared against a standard buy-and-hold baseline. Rather than comparing against a combined portfolio, the strategy's returns were benchmarked against **simply buying and holding either KO or PEP individually**. 

---

## 3. Key Findings & Conclusion

* **Risk Management:** The pairs trading strategy proved to be **much safer in the long term** compared to a basic buy-and-hold strategy. 
* **Volatility Insulation:** Because the strategy maintains a simultaneous long and short position in two highly correlated competitors, it behaves as a **market-neutral** strategy. Broad market shocks, sector downturns, or macroeconomic volatility affected both stocks relatively equally, netting out the downside risk.
* **Return Profile:** While the absolute returns were lower than simply holding one of the individual stocks during a strong bull run, the risk-adjusted returns (Sharpe ratio) were superior due to the drastic reduction in portfolio volatility and maximum drawdown.