# QuantFin

A quantitative finance project in two parts: a series of research studies on market risk, and the trading system
that grew out of them.

> **Research project, not financial advice.** It is built for an Interactive Brokers **paper** account. Test results and
> past performance don't predict real results. You are responsible for anything you run with it.

## The trading system
[`trading_architecture`](trading_architecture) runs the whole path: price data, strategies, backtests, walk-forward checks,
portfolio allocation, a dashboard and guarded paper orders. Start with its [README](trading_architecture/README.md).

A strategy only gets money if it beats simply holding every stock in its universe equally. The August 2026 audit in that
README shows why: the momentum strategy looked good on its own, but lost to that simple benchmark.

## The research studies
Each has a Word summary, and most have a Python script.

| Study | Topic |
|---|---|
| 01 | Stock returns |
| 02 | Risk regimes |
| 03 | Drawdowns |
| 04 | Volatility clustering |
| 05 | Fat tails and extreme risk |
| 06 | Measuring tails, skew and real risk |
| 07 | Tail risk and drawdown dynamics |
| 08 | Trend and market regimes |
| 09 | Trend following, in five steps (9.1 to 9.5) |
| 10 | GARCH volatility and regime decisions |
| 11 | Mean reversion (Ornstein-Uhlenbeck) |

`PHASE I Summary.docx` and `Final Architecture BluePrint.docx` tie them together.

## Data
Market data isn't included, because its providers generally don't allow sharing it.

- **Studies:** save daily S&P 500 prices as `data/raw/SP500.csv` inside the study's folder, with the columns
  `Date,Open,High,Low,Close,Volume`.
- **Trading system:** run `refresh_data.py` (Yahoo Finance) or `refresh_data_ib.py` (Interactive Brokers).

Some tests compare results with the exact prices I used, so those can fail with freshly downloaded data.

See also [QuantFlow](https://github.com/MarcMakh/quantflow), the intraday sibling of this system.
