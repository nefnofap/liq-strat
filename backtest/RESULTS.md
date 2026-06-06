# Multi-Instrument Backtest Results

Run date: **2026-06-06**
Engine: Python port of the Pine v6 strategy (`backtest/aplus_backtest.py`)
Data: Yahoo Finance hourly bars via `yfinance`

## Configuration

| Setting | Value |
|---|---|
| Chart timeframe | 1h |
| Higher timeframe (HTF) | 4h |
| HTF pivot length | 5 |
| LTF pivot length | 2 |
| Engulf body ratio | 1.0× |
| Target R | 3.0 |
| BE shift | 1.0R |
| Partial close | 50% at 2.0R |
| SL buffer | 0.15 × ATR(14) |
| Chandelier trail | 22 / 3.0× |
| POI expiration | 50 bars |
| Risk per trade | 1% of equity |
| Sessions (UTC) | London 07–10, NY 12–15, Asia 00–06 blocked |

## Per-Instrument Summary

| Symbol     | Trades | Win % | Avg R | Return % | Max DD % | Profit Factor |
|------------|-------:|------:|------:|---------:|---------:|--------------:|
| EURUSD=X   |     24 |  45.8 |  0.07 |    +1.50 |    -4.90 |          1.16 |
| GBPUSD=X   |     15 |  53.3 |  0.22 |    +3.26 |    -3.09 |          1.46 |
| JPY=X      |     15 |  20.0 | -0.38 |    -5.57 |    -7.84 |          0.43 |
| BTC-USD    |     15 |  33.3 | -0.32 |    -4.72 |    -4.72 |          0.47 |
| ETH-USD    |     15 |  53.3 |  0.51 |    +7.81 |    -2.97 |          2.24 |
| GC=F       |     12 |  41.7 | -0.27 |    -3.29 |    -3.32 |          0.52 |

## Aggregate

| Metric | Value |
|---|---|
| Total trades | 96 |
| Aggregate win % | 41.7 |
| Mean R | -0.01 |
| Median R | -0.50 |
| Sum P&L (per-instrument $10k accounts) | **-$101.32** |
| Profit Factor | 0.98 |

## Distribution of Outcomes

| Final exit reason | Count |
|---|---:|
| Stop loss (full or post-partial) | 89 |
| Final 3R target | 7 |

R-multiple percentiles: `min=-1.00, p25=-1.00, p50=-0.50, p75=+0.86, max=+2.50`.

The median of **-0.50R** is informative — it is the signature of a strategy where the **2R partial fires often, but the runner is rarely allowed to reach the full 3R target**: half the position banks +1R and the remaining half typically retraces back to break-even or stop. The chandelier trail rarely catches a multi-R move on 1h/4h FX/crypto under the current parameters.

## Reading the numbers

- **Aggregate is roughly break-even** (PF 0.98). The strategy is not catastrophically broken, but as a fully mechanical implementation it does *not* reproduce the 72% win rate claimed by the discretionary framework.
- **Best fit so far**: ETH-USD (53% / +7.8% / PF 2.24) and GBPUSD (53% / +3.3% / PF 1.46).
- **Worst fit**: USDJPY (20% / -5.6%) and BTC-USD (33% / -4.7%) — both with strong directional regimes during the test window where the engineered-sweep retracements rarely held.
- The 1h/4h pairing produces ~12–24 trades per instrument over ~2 years — i.e. one trade roughly every 4–8 weeks. That matches the framework's "selective A+ setup" intent.

## Caveats

1. **Mechanical proxy** — the script formalizes the framework but cannot capture the discretionary judgment around POI quality, FVG sharpness, and "story" of each setup that an experienced trader would apply.
2. **Single parameter set** — no optimization or walk-forward was performed. The defaults were inherited from the Pine spec.
3. **Bar-level fills** — order of execution within a bar uses a conservative *stop-first* assumption. A realistic broker simulation with slippage and bid/ask spread would degrade FX/crypto numbers further.
4. **Data source** — yfinance hourly FX data has known quality issues (gaps over weekends, occasional bad ticks). Treat the results as directional, not production-grade.
5. **No commissions/swap** — added cost would reduce per-instrument returns by roughly 0.5–1.5 % over the test window for FX.

## Reproducing

```bash
cd /path/to/liq-strat
python -m venv .venv
.venv/bin/pip install pandas numpy yfinance
.venv/bin/python backtest/aplus_backtest.py
```

Outputs:
- `backtest/summary.csv` — per-instrument metrics
- `backtest/trades.csv` — every trade with entry/exit, R-multiple, bars held, exit reason
- `backtest/last_run.log` — full run log
