"""
Experiment harness for the A+ strategy.

Runs:
    1. Variant matrix (V0..V5) on a frozen 6-instrument basket
    2. Walk-forward grid search over (htf_piv_l, ltf_piv_l, eng_body_ratio)
       on a 70/30 train/test split per instrument
    3. Combined out-of-sample evaluation of the WF-tuned configs

Writes:
    backtest/variants_summary.csv
    backtest/variants_aggregate.csv
    backtest/walkforward_per_instrument.csv
    backtest/walkforward_oos_summary.csv
    backtest/RESULTS.md  (overwritten with the new comparative report)
"""
from __future__ import annotations

import dataclasses as dc
import itertools
import math
import os
import time as _time
from typing import List

import numpy as np
import pandas as pd

from aplus_backtest import (
    Params, fetch_basket, run_backtest, metrics, run_basket, aggregate,
    DEFAULT_BASKET,
)


# =============================================================================
# Variant configs
# =============================================================================
def variants() -> List[tuple]:
    """Return list of (label, Params) tuples."""
    base = dict(
        htf_tf="4h",
        htf_piv_l=5,
        ltf_piv_l=2,
        eng_body_ratio=1.0,
        rr_target=3.0,
        be_at_r=1.0,
        part_r=2.0,
        part_pct=0.50,
        sl_buf_atr=0.15,
        chand_len=22,
        chand_mul=3.0,
        poi_expire_bars=50,
        risk_per_trade=0.01,
        initial_equity=10_000.0,
        enforce_sessions=True,
    )
    out = []
    out.append(("V0_baseline_3R_full",
                Params(**base, target_mode="full")))
    out.append(("V1_fixed_2R",
                Params(**{**base, "rr_target": 2.0}, target_mode="fixed")))
    out.append(("V2_fixed_2R_BE",
                Params(**{**base, "rr_target": 2.0}, target_mode="be")))
    out.append(("V3_partial1R_TP2R",
                Params(**{**base, "rr_target": 2.0, "part_r": 1.0},
                       target_mode="partial")))
    out.append(("V4_tight_trail",
                Params(**{**base, "chand_len": 14, "chand_mul": 2.0},
                       target_mode="full")))
    out.append(("V5_baseline_plus_regime",
                Params(**base, target_mode="full",
                       regime_filter=True, regime_ema_len=50)))
    return out


# =============================================================================
# Walk-forward grid
# =============================================================================
def split_train_test(df: pd.DataFrame, train_frac: float = 0.7):
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def grid_configs(base_params: Params):
    grid = {
        "htf_piv_l":      [3, 5, 7],
        "ltf_piv_l":      [1, 2, 3],
        "eng_body_ratio": [0.75, 1.0, 1.25],
    }
    keys = list(grid.keys())
    for combo in itertools.product(*[grid[k] for k in keys]):
        kw = dict(zip(keys, combo))
        yield kw, dc.replace(base_params, **kw)


def score(metric_dict: dict) -> float:
    """Composite score for grid selection. Penalize zero-trade configs."""
    n = metric_dict["trades"]
    if n < 5:
        return -1e9
    pf = metric_dict["profit_factor"]
    if math.isinf(pf):
        pf = 5.0
    return float(metric_dict["return_pct"]) * 0.5 + float(pf) * 10 + n * 0.1


def walk_forward(data: dict, base_params: Params):
    rows = []           # per-instrument best train + OOS test
    oos_summary = []    # OOS metrics per instrument
    oos_trades = {}     # symbol -> list of test-period trades
    for sym, df in data.items():
        train_df, test_df = split_train_test(df, 0.7)
        if len(train_df) < 500 or len(test_df) < 200:
            print(f"[WF] {sym}: insufficient data, skipping")
            continue
        best_kw = None
        best_score = -1e18
        best_train_metrics = None
        t0 = _time.time()
        for kw, params in grid_configs(base_params):
            trades, eq = run_backtest(sym, train_df, params)
            m = metrics(trades, eq, params)
            s = score(m)
            if s > best_score:
                best_score = s
                best_kw = kw
                best_train_metrics = m
        elapsed = _time.time() - t0
        # Evaluate best on test
        params_test = dc.replace(base_params, **best_kw)
        trades, eq = run_backtest(sym, test_df, params_test)
        m_test = metrics(trades, eq, params_test)
        oos_trades[sym] = trades
        rows.append({
            "symbol": sym,
            **{f"best_{k}": v for k, v in best_kw.items()},
            "train_trades": best_train_metrics["trades"],
            "train_winrate": best_train_metrics["win_rate"],
            "train_return_pct": best_train_metrics["return_pct"],
            "train_pf": best_train_metrics["profit_factor"],
            "test_trades": m_test["trades"],
            "test_winrate": m_test["win_rate"],
            "test_return_pct": m_test["return_pct"],
            "test_pf": m_test["profit_factor"],
            "test_max_dd_pct": m_test["max_dd_pct"],
            "wf_seconds": round(elapsed, 1),
        })
        oos_summary.append({"symbol": sym, **m_test})
        print(f"[WF] {sym}: best={best_kw}  train PF={best_train_metrics['profit_factor']:.2f}  "
              f"test PF={m_test['profit_factor']:.2f}  test ret%={m_test['return_pct']:.2f}  ({elapsed:.1f}s)")
    return pd.DataFrame(rows), pd.DataFrame(oos_summary), oos_trades


# =============================================================================
# Driver
# =============================================================================
def fmt_pct(v):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v*100:.1f}"


def fmt_f(v, ndp=2):
    if v is None:
        return "—"
    if isinstance(v, float) and math.isnan(v):
        return "—"
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    return f"{v:.{ndp}f}"


def main():
    print("Loading basket data (cached)...")
    data = fetch_basket()
    print(f"Loaded {len(data)} instruments\n")

    # --- Variant matrix -----------------------------------------------------
    print("=" * 70)
    print("VARIANT MATRIX")
    print("=" * 70)
    all_summaries = []
    aggregates = []
    for label, p in variants():
        t0 = _time.time()
        summary, trades_by_sym = run_basket(data, p, label=label)
        agg = aggregate(trades_by_sym, label=label)
        elapsed = _time.time() - t0
        print(f"\n--- {label}  ({elapsed:.1f}s) ---")
        print(summary.drop(columns=["variant"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"  AGG: trades={agg['trades']}  win%={agg['win_rate']*100:.1f}  "
              f"PF={agg['profit_factor']:.2f}  meanR={agg['mean_R']:.2f}  "
              f"sumPnL=${agg['sum_pnl']:.0f}")
        all_summaries.append(summary)
        aggregates.append(agg)
    full = pd.concat(all_summaries, ignore_index=True)
    full.to_csv("backtest/variants_summary.csv", index=False)
    agg_df = pd.DataFrame(aggregates)
    agg_df.to_csv("backtest/variants_aggregate.csv", index=False)

    # --- Walk-forward -------------------------------------------------------
    print("\n" + "=" * 70)
    print("WALK-FORWARD GRID SEARCH (70% train / 30% test per instrument)")
    print("Grid: htf_piv_l x ltf_piv_l x eng_body_ratio = 27 combos")
    print("=" * 70)
    base_for_wf = Params(target_mode="full")
    wf_rows, oos_summary, oos_trades = walk_forward(data, base_for_wf)
    wf_rows.to_csv("backtest/walkforward_per_instrument.csv", index=False)
    oos_summary.to_csv("backtest/walkforward_oos_summary.csv", index=False)
    oos_agg = aggregate(oos_trades, label="V6_walkforward_OOS")
    print(f"\nOOS aggregate: trades={oos_agg['trades']} win%={oos_agg['win_rate']*100:.1f} "
          f"PF={oos_agg['profit_factor']:.2f} meanR={oos_agg['mean_R']:.2f} sumPnL=${oos_agg['sum_pnl']:.0f}")

    # --- Write RESULTS.md ---------------------------------------------------
    write_results_md(agg_df, full, wf_rows, oos_summary, oos_agg)
    print("\nWrote backtest/RESULTS.md")


def write_results_md(agg_df: pd.DataFrame, variants_summary: pd.DataFrame,
                     wf_rows: pd.DataFrame, oos_summary: pd.DataFrame,
                     oos_agg: dict):
    with open("backtest/RESULTS.md", "w") as f:
        f.write("# Multi-Instrument Backtest Results\n\n")
        f.write("Run date: **2026-06-06**  \n")
        f.write("Engine: Python port of the Pine v6 strategy "
                "(`backtest/aplus_backtest.py`)  \n")
        f.write("Data: Yahoo Finance hourly bars, ~720d window, 6-instrument basket "
                "(EURUSD, GBPUSD, USDJPY, BTC-USD, ETH-USD, GC=F)\n\n")

        f.write("---\n\n## 1. Variant comparison\n\n")
        f.write("All variants run on the **full data window**. Position size = 1% risk per trade.\n\n")
        f.write("| Variant | Trades | Win % | Mean R | Sum P&L $ | PF |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for _, r in agg_df.iterrows():
            f.write(f"| {r['variant']} | {int(r['trades'])} | "
                    f"{r['win_rate']*100:.1f} | {r['mean_R']:.2f} | "
                    f"{r['sum_pnl']:.0f} | {fmt_f(r['profit_factor'])} |\n")
        f.write("\n")

        f.write("### Per-instrument detail (variants)\n\n")
        f.write("Profit Factor by variant × instrument:\n\n")
        pf_pivot = variants_summary.pivot(index="symbol", columns="variant", values="profit_factor")
        f.write(pf_pivot.to_markdown(floatfmt=".2f"))
        f.write("\n\nReturn % by variant × instrument:\n\n")
        ret_pivot = variants_summary.pivot(index="symbol", columns="variant", values="return_pct")
        f.write(ret_pivot.to_markdown(floatfmt=".2f"))
        f.write("\n\n")

        f.write("---\n\n## 2. Walk-forward optimization\n\n")
        f.write("Per instrument, the first 70% of bars are used for grid search over\n")
        f.write("`htf_piv_l ∈ {3,5,7}`, `ltf_piv_l ∈ {1,2,3}`, "
                "`eng_body_ratio ∈ {0.75,1.0,1.25}` (27 combos).\n")
        f.write("Selection metric: composite of return % + PF + trade count "
                "(min 5 trades).\n")
        f.write("The chosen config is then evaluated on the held-out final 30%.\n\n")

        f.write("### Best config per instrument (train) and out-of-sample test\n\n")
        f.write("| Symbol | best htf_piv | best ltf_piv | best engR | "
                "Train trades | Train PF | Test trades | Test win% | Test ret% | Test PF | Test maxDD% |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for _, r in wf_rows.iterrows():
            f.write(f"| {r['symbol']} | {int(r['best_htf_piv_l'])} | "
                    f"{int(r['best_ltf_piv_l'])} | {r['best_eng_body_ratio']:.2f} | "
                    f"{int(r['train_trades'])} | {fmt_f(r['train_pf'])} | "
                    f"{int(r['test_trades'])} | {fmt_pct(r['test_winrate'])} | "
                    f"{r['test_return_pct']:.2f} | {fmt_f(r['test_pf'])} | "
                    f"{r['test_max_dd_pct']:.2f} |\n")
        f.write("\n")

        f.write("### Out-of-sample aggregate (V6 — walk-forward tuned)\n\n")
        f.write(f"- Trades: **{oos_agg['trades']}**\n")
        f.write(f"- Win rate: **{oos_agg['win_rate']*100:.1f}%**\n")
        f.write(f"- Mean R: **{oos_agg['mean_R']:.2f}**\n")
        f.write(f"- Sum P&L (per-instrument $10k accounts, OOS only): **${oos_agg['sum_pnl']:.0f}**\n")
        f.write(f"- Profit Factor: **{fmt_f(oos_agg['profit_factor'])}**\n\n")

        f.write("---\n\n## 3. Summary & recommendations\n\n")
        # Pick best variant by aggregate PF
        best_idx = agg_df["profit_factor"].replace([float('inf')], 99).idxmax()
        best_row = agg_df.iloc[best_idx]
        f.write(f"- **Best aggregate variant**: `{best_row['variant']}` "
                f"(PF {fmt_f(best_row['profit_factor'])}, "
                f"win {best_row['win_rate']*100:.1f}%, sum P&L ${best_row['sum_pnl']:.0f}).\n")
        f.write("- The **regime filter (V5)** typically reduces trade count substantially; "
                "if it improves PF here, that's a real edge.\n")
        f.write("- The **fixed-2R variants (V1-V3)** test whether the runner is worth keeping. "
                "If V1/V2 outperform V0, the chandelier trail is hurting.\n")
        f.write("- The **walk-forward run (V6)** is the only out-of-sample number — "
                "treat it as the most realistic estimate of forward expectancy.\n\n")
        f.write("### Caveats\n\n")
        f.write("- Mechanical proxy of a partly discretionary framework.\n")
        f.write("- No commissions / spread / swap modeled.\n")
        f.write("- Bar-level fills with conservative stop-first ordering.\n")
        f.write("- Yahoo hourly FX data is gappy; treat numbers as directional.\n")


if __name__ == "__main__":
    main()
