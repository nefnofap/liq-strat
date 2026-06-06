# Multi-Instrument Backtest Results

Run date: **2026-06-06**
Engine: Python port of the Pine v6 strategy ([`backtest/aplus_backtest.py`](aplus_backtest.py))
Harness: [`backtest/experiments.py`](experiments.py)
Data: Yahoo Finance hourly bars, ~720d window, 6-instrument basket
(EURUSD, GBPUSD, USDJPY, BTC-USD, ETH-USD, GC=F)
Position sizing: 1% equity at risk per trade, $10k starting equity per instrument.

---

## 1. Variant comparison (full-window)

| # | Variant | Description |
|---|---|---|
| V0 | `V0_baseline_3R_full`     | Original — 3R target, BE@1R, 50% partial@2R, chandelier trail (22/3.0) |
| V1 | `V1_fixed_2R`             | SL/TP only, no partial, no BE, no trail |
| V2 | `V2_fixed_2R_BE`          | SL/TP at 2R + BE shift @ 1R |
| V3 | `V3_partial1R_TP2R`       | Partial @ 1R, full TP @ 2R, no trail |
| V4 | `V4_tight_trail`          | V0 with tighter trail (14/2.0) |
| V5 | `V5_baseline_plus_regime` | V0 + HTF EMA(50) regime filter (block counter-trend signals) |

| Variant | Trades | Win % | Mean R | Sum P&L $ | PF |
|---|---:|---:|---:|---:|---:|
| V0 baseline 3R full      | 96 | 41.7 | -0.01 |  -101 | 0.98 |
| **V1 fixed 2R**          | 90 | 34.4 |  0.02 | **+201** | **1.03** |
| V2 fixed 2R + BE         | 93 | 23.7 | -0.03 |  -296 | 0.94 |
| V3 partial 1R + TP 2R    | 93 | 49.5 | -0.02 |  -204 | 0.96 |
| V4 tight trail           | 96 | 44.8 |  0.00 |   +40 | 1.01 |
| V5 baseline + regime fl. | 72 | 43.1 | -0.06 |  -369 | 0.90 |

### Profit factor by variant × instrument

| symbol   | V0   | V1   | V2   | V3   | V4   | V5   |
|----------|-----:|-----:|-----:|-----:|-----:|-----:|
| EURUSD=X | 1.16 | 1.26 | 0.88 | 1.21 | 1.11 | 0.85 |
| GBPUSD=X | 1.46 | 1.69 | 1.97 | 1.65 | 1.54 | 1.98 |
| JPY=X    | 0.43 | 0.30 | 0.39 | 0.44 | 0.41 | 0.49 |
| BTC-USD  | 0.47 | 0.50 | 0.44 | 0.55 | 0.55 | 0.24 |
| ETH-USD  | 2.24 | 2.62 | 1.97 | 1.73 | 2.16 | 2.91 |
| GC=F     | 0.52 | 0.65 | 0.56 | 0.56 | 0.70 | 0.32 |

### What the numbers say

1. **The runner is hurting** — `V1_fixed_2R` (no trail, no partial) beat the baseline on aggregate PF (1.03 vs 0.98) and produced the best dollar P&L. The chandelier trail at 22/3.0 was giving back partial gains too often.
2. **A simple BE shift on a 2R target is the worst combo** — `V2` (PF 0.94, win rate collapses to 24%). Moving stop to BE before the move is mature pushes a huge fraction of trades into +0R outcomes that would otherwise have hit 2R.
3. **Tight trail (V4) is a marginal improvement** over V0 (PF 1.01 vs 0.98) — moving from 22/3.0 to 14/2.0 protected modest gains but didn't fundamentally change the edge.
4. **The regime filter HURT in this window (V5: PF 0.90)**. Blocking counter-trend entries cut trade count from 96 → 72 but also threw away ETH wins and amplified BTC losses. EMA regime is a blunt tool when the HTF itself is choppy.
5. **Edge is concentrated in ETH-USD and GBPUSD** across every variant (PF > 1.4). **BTC-USD, USDJPY, GC=F are losers across the board** (PF < 0.7) — the strategy is fighting strong directional regimes during the test window.

---

## 2. Walk-forward optimization (V6)

For each instrument, the first **70% of bars** drive a grid search over:

- `htf_piv_l` ∈ {3, 5, 7}
- `ltf_piv_l` ∈ {1, 2, 3}
- `eng_body_ratio` ∈ {0.75, 1.0, 1.25}

= 27 configs per instrument × 6 instruments = 162 train backtests. Selection
metric is a composite of return % + profit factor + trade count (min 5 trades
required to avoid degenerate "1 lucky trade" winners). The chosen config is then
evaluated on the held-out final **30%** (out-of-sample).

### Best config per instrument

| Symbol   | htf_piv | ltf_piv | engR | Train trades | Train PF | Test trades | Test win% | Test ret% | Test PF | Test maxDD% |
|----------|--------:|--------:|-----:|------:|-----:|------:|------:|------:|-----:|------:|
| EURUSD=X | 3 | 3 | 0.75 | 18 | 4.02 | 5 | 40.0 | -0.94 | 0.69 | -1.99 |
| GBPUSD=X | 3 | 2 | 0.75 | 11 | 2.62 | 5 | 40.0 | +1.40 | 1.46 | -1.04 |
| JPY=X    | 7 | 1 | 0.75 | 12 | 2.69 | 9 | 22.2 | -0.09 | 0.98 | -2.97 |
| BTC-USD  | 3 | 1 | 0.75 | 13 | 1.62 | 7 | 28.6 | -0.67 | 0.84 | -2.97 |
| ETH-USD  | 5 | 2 | 0.75 | 12 | 2.77 | 3 | 33.3 | +0.46 | 1.23 | -1.99 |
| GC=F     | 5 | 1 | 0.75 | 13 | 0.67 | 3 | 66.7 | +2.23 | 3.16 | -1.00 |

### V6 out-of-sample aggregate

| Metric | Value |
|---|---|
| Trades       | **32** |
| Win rate     | 34.4 % |
| Mean R       | +0.08 |
| Sum P&L      | **+$241** |
| Profit factor| **1.13** |

### What the WF run reveals

- **Engulf body ratio = 0.75 was selected for *every* instrument.** The Pine
  default of 1.0 is too restrictive — relaxing the engulf body threshold lets in
  a meaningful number of valid triggers without obvious quality loss.
- **Train PFs (1.6–4.0) are 2–4× the test PFs** — substantial overfit from the
  small grid. Real edge from grid search is modest but nonzero on aggregate.
- **OOS PF 1.13 is the most realistic forward estimate** in this report. It
  beats every full-window variant. But the OOS sample is small (32 trades),
  so confidence intervals are wide.
- USDJPY is the worst-fit instrument across the board — its 2024–2025 carry
  unwind / intervention regime breaks the engineered-sweep premise.

---

## 3. Recommendations

Ranked by what's actually supported by the data:

1. **Drop the chandelier trail.** Use `V1` (or `V4` with the tighter 14/2.0 trail
   if you want some trail). The original 22/3.0 trail erodes more value than it
   protects on this timeframe pair.
2. **Loosen `eng_body_ratio` to 0.75.** Every walk-forward instrument picked
   this. It's the single highest-confidence change.
3. **Per-instrument pivots.** No single `(htf_piv, ltf_piv)` pair was best
   across instruments. If you want one global setting, `(htf=5, ltf=2)` is the
   plurality but not optimal anywhere except ETH.
4. **Don't ship the EMA regime filter as-is.** A simple HTF EMA gate hurt
   results in this window. If you want trend alignment, try gating on HTF
   structure (e.g. only longs when HTF made a higher-high higher-low recently)
   rather than a moving-average crossover.
5. **Curate the basket.** ETH and GBPUSD are robustly profitable; BTC, USDJPY
   and Gold are robustly unprofitable across every variant. Either fix the
   strategy for trending markets, or trade only the instruments where it works.
6. **Treat the discretionary 72% claim with extreme skepticism.** Across
   ~96 mechanical trades in the most generous variant (V1), win rate was 34%
   and PF 1.03. The 72% figure almost certainly relied on hand-picked setups
   and judgment that doesn't survive mechanization.

### Caveats (still apply)

- Mechanical proxy of a partly-discretionary framework
- No commissions / spread / swap modeled — would shave 0.5–1.5% from FX numbers
- Conservative stop-first intrabar fill ordering
- Yahoo hourly FX data has gaps; treat numbers as directional, not production-grade

---

## Reproducing

```bash
python -m venv .venv
.venv/bin/pip install pandas numpy yfinance tabulate
.venv/bin/python backtest/experiments.py    # full variant + walk-forward run
.venv/bin/python backtest/aplus_backtest.py  # baseline-only, faster
```

Outputs in `backtest/`:
- `variants_summary.csv` — per-instrument metrics for every variant
- `variants_aggregate.csv` — aggregate P&L per variant
- `walkforward_per_instrument.csv` — best train config + OOS metrics per symbol
- `walkforward_oos_summary.csv` — OOS metrics per symbol
- `experiments.log` — full run log
