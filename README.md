# A+ Advanced Liquidity Strategy

A Pine Script v6 trading strategy for TradingView that automates the **A+ Advanced Liquidity** framework: identify engineered liquidity sweeps that move price from *efficient* zones (consolidation / Order Blocks) into *inefficient* zones (Fair Value Gaps / momentum legs), then enter on a Lower-Timeframe (LTF) confirmation inside the London or New York session.

> File: [`aplus_liquidity_strategy.pine`](aplus_liquidity_strategy.pine)

---

## How it works

The script orchestrates a 7-stage pipeline:

| # | Stage | Where |
|---|---|---|
| 1 | Detect Higher Timeframe (HTF) **CHoCH** then a continuation **BOS** in the new direction (the "A-Type" structure) | HTF |
| 2 | Capture the **POI** = last opposite-color HTF candle before the BOS impulse (demand for longs, supply for shorts) | HTF |
| 3 | Track **engineered liquidity** = a micro pivot opposite to bias formed *after* the BOS (sell-side liquidity above demand, buy-side liquidity below supply) | LTF |
| 4 | Wait for price to **sweep** the engineered level **and** tap the POI on the same wick | Chart TF |
| 5 | Enforce **session filter**: London or New York only; Asia signals are blocked | Chart TF |
| 6 | LTF **fractal CHoCH** against the sweep (close beyond the most recent confirmed micro pivot) | Chart TF |
| 7 | LTF **engulfing candle** moving away from zone with body ≥ previous body — fires the entry | Chart TF |

After entry the position is managed by a single, configurable risk model:

- **Stop loss** = swept extreme ± `ATR(14) × buffer` (default `0.15 × ATR`)
- **Take profit** = `R × rrTarget` (default `3R`)
- **Break-even** shift when price reaches `R × beAtR` (default `1R`)
- **Partial close** of `partPct` (default 50%) at `R × partR` (default `2R`)
- **Runner trail** with a Chandelier exit (`length`, `ATR mult`)

---

## Inputs

Grouped in the strategy settings panel:

### 1 — Higher Timeframe
| Input | Default | Notes |
|---|---|---|
| HTF | `60` (1h) | Structural timeframe used to find A-Type setups |
| HTF Swing Pivot Length | `5` | Bars left/right for HTF pivots |

### 2 — Lower Timeframe (Chart)
| Input | Default | Notes |
|---|---|---|
| LTF Swing Pivot Length | `2` | Pivots used for engineered liquidity + LTF CHoCH |
| Engulf body ≥ prev body × | `1.0` | Strength filter on the trigger candle |

### 3 — Session Filter
| Input | Default | Notes |
|---|---|---|
| Session Timezone | `GMT` | `GMT` / `America/New_York` / `Europe/London` / `Asia/Tokyo` / `exchange` |
| Trade London | `true` | London session window |
| London Session | `0700-1000` | HHMM-HHMM in chosen TZ |
| Trade New York | `true` | NY session window |
| New York Session | `1200-1500` | HHMM-HHMM in chosen TZ |
| Block Asia Signals | `true` | Hard-block during Asia |
| Asia (block) Window | `0000-0600` | Asia kill window |

### 4 — Risk Management
| Input | Default | Notes |
|---|---|---|
| Target R Multiple | `3.0` | Final TP |
| Move SL → BE at R | `1.0` | Break-even trigger |
| Partial Close at R | `2.0` | Partial trigger |
| Partial Close % | `50` | Size of partial |
| SL Buffer (ATR mult) | `0.15` | Pad beyond swept extreme |
| Trail Runner (Chandelier) | `true` | Trail the remaining size |
| Chandelier Lookback | `22` | |
| Chandelier ATR Mult | `3.0` | |
| POI Expiration (chart bars) | `50` | Cancel a setup if POI is not mitigated in time |

### 5 — Visuals
Toggles for HTF POIs, sweep lines, CHoCH/BOS markers, and entry signals.

---

## How to load it on TradingView

1. Open any chart on TradingView (this is your **LTF / chart timeframe** — typically 5m or 15m).
2. Open the **Pine Editor** (bottom panel) → *Open* → *New blank strategy*.
3. Paste the contents of [`aplus_liquidity_strategy.pine`](aplus_liquidity_strategy.pine) and click **Save** then **Add to chart**.
4. Click the gear icon on the strategy in the chart to tune inputs. The default `HTF = 60` works well when the chart is on 5m or 15m.
5. Use the **Strategy Tester** tab to inspect performance, equity curve, and trade list.

> **Tip:** The framework is designed for ratio-based execution, so `Properties → Order size` can stay at the default *2% of equity*. Use `process_orders_on_close = true` (already configured) for realistic backtest fills.

---

## Design notes & caveats

- The "A-Type" detector is intentionally strict: it requires CHoCH **then** BOS in the same direction. A simple BOS is not enough.
- Engineered liquidity is approximated as the most recent LTF pivot opposite to bias whose level lies **between** the current price and the POI. If no such pivot exists, the wick into the POI itself is treated as the engineered event ("internal sweep" of the OB).
- Stop placement uses the **swept extreme** (low for longs, high for shorts) plus an ATR buffer — this is the "minimal distance" anchor described in the framework.
- The script uses Pine v6 native `request.security` with `barmerge.lookahead_off` to avoid HTF lookahead bias.
- All chained conditionals use `if / else if / else` (multi-line ternaries are unreliable in Pine v6).

---

## Disclaimer

This is research/educational code. Backtest results do **not** guarantee future performance. Always paper-trade before risking capital, and verify the strategy on the symbols and timeframes you actually trade.

---

## Backtest

A Python port of the strategy is included for offline multi-instrument backtesting:

- Engine: [`backtest/aplus_backtest.py`](backtest/aplus_backtest.py)
- Latest results: [`backtest/RESULTS.md`](backtest/RESULTS.md)

Most recent run (1h chart / 4h HTF, 2-year window):

| Symbol | Trades | Win % | Return % | PF |
|---|---:|---:|---:|---:|
| EURUSD=X | 24 | 45.8 | +1.50 | 1.16 |
| GBPUSD=X | 15 | 53.3 | +3.26 | 1.46 |
| JPY=X    | 15 | 20.0 | -5.57 | 0.43 |
| BTC-USD  | 15 | 33.3 | -4.72 | 0.47 |
| ETH-USD  | 15 | 53.3 | +7.81 | 2.24 |
| GC=F     | 12 | 41.7 | -3.29 | 0.52 |
| **Aggregate** | **96** | **41.7** | — | **0.98** |

The mechanical port comes in roughly break-even. See `backtest/RESULTS.md` for the full distribution, exit-reason breakdown, and caveats.

To reproduce:

```bash
python -m venv .venv
.venv/bin/pip install pandas numpy yfinance
.venv/bin/python backtest/aplus_backtest.py
```
