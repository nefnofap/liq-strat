"""
Experiment harness — v2 (framework-grounded improvements).

Runs:
    1. Original V0..V5 (still here for regression)
    2. v2 individual improvements W1..W6 stacked on the V1 base (best from v1)
    3. v2 stacked best W7
    4. Walk-forward grid on the W7 stacked variant
    5. Per-instrument optimal config from walk-forward (V6) re-evaluated OOS

Writes:
    backtest/variants_summary.csv
    backtest/variants_aggregate.csv
    backtest/walkforward_per_instrument.csv
    backtest/walkforward_oos_summary.csv
    backtest/RESULTS.md
"""
from __future__ import annotations

import dataclasses as dc
import itertools
import math
import time as _time
from typing import List

import numpy as np
import pandas as pd

from aplus_backtest import (
    Params, fetch_basket, run_backtest, metrics, run_basket, aggregate,
)


# =============================================================================
# Variant configs
# =============================================================================
def base_kwargs():
    return dict(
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


def variants() -> List[tuple]:
    out = []
    base = base_kwargs()

    # ---- v1 variants (regression) ----
    out.append(("V0_baseline_3R_full", Params(**base, target_mode="full")))
    out.append(("V1_fixed_2R", Params(**{**base, "rr_target": 2.0}, target_mode="fixed")))
    out.append(("V4_tight_trail",
                Params(**{**base, "chand_len": 14, "chand_mul": 2.0}, target_mode="full")))

    # V1b: V1 with engulf 0.75 (the WF finding)
    v1b = {**base, "rr_target": 2.0, "eng_body_ratio": 0.75}
    out.append(("V1b_fixed_2R_eng075", Params(**v1b, target_mode="fixed")))

    # ---- Individual filter additions on V1b ----
    out.append(("W1_fvg_lookback5",
                Params(**v1b, target_mode="fixed", require_fvg=True, fvg_lookback=5)))
    out.append(("W3_impulse_05",
                Params(**v1b, target_mode="fixed", min_bos_body_ratio=0.5)))
    out.append(("W3b_impulse_07",
                Params(**v1b, target_mode="fixed", min_bos_body_ratio=0.7)))
    out.append(("W5_adaptive_tp",
                Params(**v1b, target_mode="fixed", adaptive_tp=True, adaptive_tp_max_R=5.0)))
    out.append(("W6_time_stop",
                Params(**v1b, target_mode="fixed", time_stop_bars=8, time_stop_R=0.5)))
    out.append(("W6b_time_stop_12_03",
                Params(**v1b, target_mode="fixed", time_stop_bars=12, time_stop_R=0.3)))
    out.append(("W10_displacement_05ATR",
                Params(**v1b, target_mode="fixed", min_displacement_atr=0.5)))
    out.append(("W10b_displacement_10ATR",
                Params(**v1b, target_mode="fixed", min_displacement_atr=1.0)))

    # ---- Relaxations on V1b ----
    out.append(("R1_no_choch",
                Params(**v1b, target_mode="fixed", relax_choch=True)))
    out.append(("R2_no_engulf",
                Params(**v1b, target_mode="fixed", relax_engulf=True)))
    out.append(("R3_just_sweep",
                Params(**v1b, target_mode="fixed", relax_choch=True, relax_engulf=True)))
    out.append(("R3a_just_sweep_plus_fvg",
                Params(**v1b, target_mode="fixed", relax_choch=True, relax_engulf=True,
                       require_fvg=True, fvg_lookback=5)))
    out.append(("R3b_just_sweep_plus_displacement",
                Params(**v1b, target_mode="fixed", relax_choch=True, relax_engulf=True,
                       min_displacement_atr=1.0)))

    # ---- Stacked combinations of survivors ----
    out.append(("S1_impulse_plus_timestop",
                Params(**v1b, target_mode="fixed",
                       min_bos_body_ratio=0.5,
                       time_stop_bars=10, time_stop_R=0.5)))
    out.append(("S2_impulse_plus_displacement",
                Params(**v1b, target_mode="fixed",
                       min_bos_body_ratio=0.5,
                       min_displacement_atr=0.5)))
    out.append(("S3_impulse_plus_FVG",
                Params(**v1b, target_mode="fixed",
                       min_bos_body_ratio=0.5,
                       require_fvg=True, fvg_lookback=5)))
    out.append(("S4_all_quality_filters",
                Params(**v1b, target_mode="fixed",
                       min_bos_body_ratio=0.5,
                       require_fvg=True, fvg_lookback=5,
                       min_displacement_atr=0.5,
                       time_stop_bars=10, time_stop_R=0.5)))
    out.append(("S5_relax_engulf_plus_impulse",
                Params(**v1b, target_mode="fixed",
                       relax_engulf=True, min_bos_body_ratio=0.5,
                       require_fvg=True, fvg_lookback=5)))

    # ---- FINAL candidates ----
    out.append(("FINAL_impulse07",
                Params(**v1b, target_mode="fixed",
                       min_bos_body_ratio=0.7)))
    out.append(("FINAL_impulse07_timestop",
                Params(**v1b, target_mode="fixed",
                       min_bos_body_ratio=0.7,
                       time_stop_bars=10, time_stop_R=0.4)))
    out.append(("FINAL_impulse07_adaptiveTP",
                Params(**v1b, target_mode="fixed",
                       min_bos_body_ratio=0.7,
                       adaptive_tp=True, adaptive_tp_max_R=4.0)))
    return out


# =============================================================================
# Walk-forward grid (on the v2 stacked variant)
# =============================================================================
def split_train_test(df: pd.DataFrame, train_frac: float = 0.7):
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def grid_configs(base_params: Params):
    grid = {
        "htf_piv_l":      [3, 5, 7],
        "ltf_piv_l":      [1, 2, 3],
        "eng_body_ratio": [0.5, 0.75, 1.0],
    }
    keys = list(grid.keys())
    for combo in itertools.product(*[grid[k] for k in keys]):
        kw = dict(zip(keys, combo))
        yield kw, dc.replace(base_params, **kw)


def score(metric_dict: dict) -> float:
    n = metric_dict["trades"]
    if n < 5:
        return -1e9
    pf = metric_dict["profit_factor"]
    if math.isinf(pf):
        pf = 5.0
    return float(metric_dict["return_pct"]) * 0.5 + float(pf) * 10 + n * 0.1


def walk_forward(data: dict, base_params: Params, label: str):
    rows, oos_summary = [], []
    oos_trades = {}
    for sym, df in data.items():
        train_df, test_df = split_train_test(df, 0.7)
        if len(train_df) < 500 or len(test_df) < 200:
            continue
        best_kw, best_score, best_train = None, -1e18, None
        t0 = _time.time()
        for kw, params in grid_configs(base_params):
            trades, eq = run_backtest(sym, train_df, params)
            m = metrics(trades, eq, params)
            s = score(m)
            if s > best_score:
                best_score, best_kw, best_train = s, kw, m
        elapsed = _time.time() - t0
        params_test = dc.replace(base_params, **best_kw)
        trades, eq = run_backtest(sym, test_df, params_test)
        m_test = metrics(trades, eq, params_test)
        oos_trades[sym] = trades
        rows.append({
            "label": label,
            "symbol": sym,
            **{f"best_{k}": v for k, v in best_kw.items()},
            "train_trades": best_train["trades"],
            "train_pf": best_train["profit_factor"],
            "test_trades": m_test["trades"],
            "test_winrate": m_test["win_rate"],
            "test_return_pct": m_test["return_pct"],
            "test_pf": m_test["profit_factor"],
            "test_max_dd_pct": m_test["max_dd_pct"],
            "wf_seconds": round(elapsed, 1),
        })
        oos_summary.append({"label": label, "symbol": sym, **m_test})
        print(f"[WF/{label}] {sym}: best={best_kw}  train PF={best_train['profit_factor']:.2f}  "
              f"test PF={m_test['profit_factor']:.2f}  ret%={m_test['return_pct']:.2f}  ({elapsed:.1f}s)")
    return pd.DataFrame(rows), pd.DataFrame(oos_summary), oos_trades


# =============================================================================
# Driver
# =============================================================================
def fmt_pct(v):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v*100:.1f}"


def fmt_f(v, ndp=2):
    if v is None: return "—"
    if isinstance(v, float) and math.isnan(v): return "—"
    if isinstance(v, float) and math.isinf(v): return "inf"
    return f"{v:.{ndp}f}"


def main():
    print("Loading basket data (cached)...")
    data = fetch_basket()
    print(f"Loaded {len(data)} instruments\n")

    print("=" * 70); print("VARIANT MATRIX (v1 + v2)"); print("=" * 70)
    all_summaries, aggregates = [], []
    for label, p in variants():
        t0 = _time.time()
        summary, trades_by_sym = run_basket(data, p, label=label)
        agg = aggregate(trades_by_sym, label=label)
        elapsed = _time.time() - t0
        print(f"{label}  ({elapsed:.1f}s)  trades={agg['trades']}  "
              f"win%={agg['win_rate']*100:.1f}  PF={agg['profit_factor']:.2f}  "
              f"meanR={agg['mean_R']:.2f}  sum=${agg['sum_pnl']:.0f}")
        all_summaries.append(summary)
        aggregates.append(agg)
    full = pd.concat(all_summaries, ignore_index=True)
    full.to_csv("backtest/variants_summary.csv", index=False)
    agg_df = pd.DataFrame(aggregates)
    agg_df.to_csv("backtest/variants_aggregate.csv", index=False)

    # Pick best stacked or filter variant by aggregate PF (excluding zero-trade configs)
    candidates = [a for a in aggregates if a["variant"].startswith(("W", "S", "R"))
                  and a["trades"] >= 10]
    if candidates:
        best_v2 = max(candidates, key=lambda a: a["profit_factor"]
                      if not math.isinf(a["profit_factor"]) else 99)
    else:
        best_v2 = max(aggregates, key=lambda a: a["profit_factor"]
                      if not math.isinf(a["profit_factor"]) else 99)
    print(f"\nBest improved variant: {best_v2['variant']} "
          f"(PF {fmt_f(best_v2['profit_factor'])}, sum=${best_v2['sum_pnl']:.0f}, "
          f"trades={best_v2['trades']})")

    # Walk-forward on the V1b base (fixed 2R + 0.75 engulf, no v2 features) for regression,
    # and on the best v2 variant.
    base_v1b = Params(**{**base_kwargs(), "rr_target": 2.0, "eng_body_ratio": 0.75},
                      target_mode="fixed")
    base_v2  = next(p for label, p in variants() if label == best_v2["variant"])

    print("\n" + "=" * 70)
    print(f"WALK-FORWARD: V1b (fixed 2R + 0.75 engulf, baseline-class)")
    print("=" * 70)
    wf_v1, oos_v1_summary, oos_v1_trades = walk_forward(data, base_v1b, "V1b_WF")
    oos_v1_agg = aggregate(oos_v1_trades, "V6_v1b_walkforward_OOS")
    print(f"  V1b OOS: trades={oos_v1_agg['trades']}  win%={oos_v1_agg['win_rate']*100:.1f}  "
          f"PF={fmt_f(oos_v1_agg['profit_factor'])}  sum=${oos_v1_agg['sum_pnl']:.0f}")

    print("\n" + "=" * 70)
    print(f"WALK-FORWARD: best v2 stacked = {best_v2['variant']}")
    print("=" * 70)
    wf_v2, oos_v2_summary, oos_v2_trades = walk_forward(data, base_v2, "v2_WF")
    oos_v2_agg = aggregate(oos_v2_trades, f"V7_{best_v2['variant']}_OOS")
    print(f"  v2 OOS: trades={oos_v2_agg['trades']}  win%={oos_v2_agg['win_rate']*100:.1f}  "
          f"PF={fmt_f(oos_v2_agg['profit_factor'])}  sum=${oos_v2_agg['sum_pnl']:.0f}")

    wf_combined = pd.concat([wf_v1, wf_v2], ignore_index=True)
    wf_combined.to_csv("backtest/walkforward_per_instrument.csv", index=False)
    oos_combined = pd.concat([oos_v1_summary, oos_v2_summary], ignore_index=True)
    oos_combined.to_csv("backtest/walkforward_oos_summary.csv", index=False)

    # Curated basket: ETH + GBPUSD only
    print("\n" + "=" * 70)
    print("CURATED BASKET (ETH + GBPUSD only) on best v2 variant")
    print("=" * 70)
    curated = {k: v for k, v in data.items() if k in ("ETH-USD", "GBPUSD=X")}
    summary_c, trades_c = run_basket(curated, base_v2, label=f"CUR_{best_v2['variant']}")
    agg_c = aggregate(trades_c, f"CUR_{best_v2['variant']}")
    print(summary_c.drop(columns=['variant']).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"  Curated AGG: trades={agg_c['trades']} win%={agg_c['win_rate']*100:.1f} "
          f"PF={fmt_f(agg_c['profit_factor'])} sum=${agg_c['sum_pnl']:.0f}")

    write_results_md(agg_df, full, wf_combined, oos_combined,
                     oos_v1_agg, oos_v2_agg, agg_c, summary_c, best_v2)
    print("\nWrote backtest/RESULTS.md")


def write_results_md(agg_df, variants_summary, wf_rows, oos_summary,
                     oos_v1_agg, oos_v2_agg, curated_agg, curated_summary, best_v2):
    f = open("backtest/RESULTS.md", "w")
    f.write("# Multi-Instrument Backtest Results — v2\n\n")
    f.write("Run date: **2026-06-06**  \n")
    f.write("Engine: Python port of the Pine v6 strategy with framework-grounded improvements "
            "([`aplus_backtest.py`](aplus_backtest.py))  \n")
    f.write("Harness: [`experiments.py`](experiments.py)  \n")
    f.write("Data: Yahoo Finance hourly bars, ~720d window, 6-instrument basket "
            "(EURUSD, GBPUSD, USDJPY, BTC-USD, ETH-USD, GC=F)\n\n")

    f.write("## TL;DR\n\n")
    f.write(f"- Best v2 stacked variant: **`{best_v2['variant']}`** "
            f"(PF {fmt_f(best_v2['profit_factor'])}, sum P&L ${best_v2['sum_pnl']:.0f}, "
            f"{best_v2['trades']} trades)\n")
    f.write(f"- Best v1 OOS (walk-forward): PF {fmt_f(oos_v1_agg['profit_factor'])}, "
            f"sum ${oos_v1_agg['sum_pnl']:.0f}, {oos_v1_agg['trades']} trades\n")
    f.write(f"- Best v2 OOS (walk-forward on stacked variant): "
            f"PF {fmt_f(oos_v2_agg['profit_factor'])}, "
            f"sum ${oos_v2_agg['sum_pnl']:.0f}, {oos_v2_agg['trades']} trades\n")
    f.write(f"- **Curated basket (ETH + GBPUSD)** on best v2 variant: "
            f"PF {fmt_f(curated_agg['profit_factor'])}, "
            f"sum ${curated_agg['sum_pnl']:.0f}, {curated_agg['trades']} trades\n\n")

    f.write("---\n\n## 1. Variant comparison (full window)\n\n")
    f.write("All variants run on the **full 6-instrument basket / full data window**, "
            "1% risk per trade.\n\n")
    f.write("| Variant | Trades | Win % | Mean R | Sum P&L $ | PF |\n")
    f.write("|---|---:|---:|---:|---:|---:|\n")
    for _, r in agg_df.iterrows():
        f.write(f"| `{r['variant']}` | {int(r['trades'])} | "
                f"{r['win_rate']*100:.1f} | {r['mean_R']:.2f} | "
                f"{r['sum_pnl']:.0f} | {fmt_f(r['profit_factor'])} |\n")
    f.write("\n")

    f.write("### Variant key\n\n")
    f.write("- `V0` — original baseline (3R + BE @ 1R + 50% partial @ 2R + chandelier trail 22/3)\n")
    f.write("- `V1` — fixed 2R, no partial, no trail, no BE (the v1 winner)\n")
    f.write("- `V4` — V0 with tighter trail (14/2.0)\n")
    f.write("- `V1b` — V1 + `eng_body_ratio = 0.75` (winning WF setting from v1 run)\n\n")
    f.write("**Filter additions on V1b:**\n")
    f.write("- `W1` — + LTF Fair Value Gap confirmation (5-bar lookback)\n")
    f.write("- `W3` / `W3b` — + HTF impulse strength filter (BOS body ≥ 0.5× / 0.7× of 10-bar median)\n")
    f.write("- `W5` — + adaptive TP at next HTF swing (capped at 5R)\n")
    f.write("- `W6` / `W6b` — + time-based exit (8 bars / 0.5R, or 12 bars / 0.3R)\n")
    f.write("- `W10` / `W10b` — + min displacement from sweep extreme (0.5× / 1.0× ATR)\n\n")
    f.write("**Relaxations on V1b:**\n")
    f.write("- `R1` — drop LTF CHoCH requirement\n")
    f.write("- `R2` — drop engulfing requirement\n")
    f.write("- `R3` — drop both (just sweep + session)\n")
    f.write("- `R3a` / `R3b` — relaxed entry + FVG / displacement quality filter\n\n")
    f.write("**Stacked combos:**\n")
    f.write("- `S1` — impulse + time stop\n")
    f.write("- `S2` — impulse + displacement\n")
    f.write("- `S3` — impulse + FVG\n")
    f.write("- `S4` — all quality filters (impulse + FVG + displacement + time stop)\n")
    f.write("- `S5` — relax engulf + impulse + FVG\n\n")

    f.write("### PF heatmap (variant × instrument)\n\n")
    pf_pivot = variants_summary.pivot(index="symbol", columns="variant", values="profit_factor")
    f.write(pf_pivot.to_markdown(floatfmt=".2f"))
    f.write("\n\n")

    f.write("---\n\n## 2. Walk-forward optimization\n\n")
    f.write("Per instrument: first 70% of bars used for grid search over\n")
    f.write("`htf_piv_l ∈ {3,5,7}` × `ltf_piv_l ∈ {1,2,3}` × "
            "`eng_body_ratio ∈ {0.5,0.75,1.0}` (27 combos). Out-of-sample test "
            "on the held-out final 30%.\n\n")
    f.write("### Per-instrument best train + OOS test\n\n")
    f.write("| Label | Symbol | htf_piv | ltf_piv | engR | Train PF | "
            "Test trades | Test win% | Test ret% | Test PF | Test maxDD% |\n")
    f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for _, r in wf_rows.iterrows():
        f.write(f"| {r['label']} | {r['symbol']} | {int(r['best_htf_piv_l'])} | "
                f"{int(r['best_ltf_piv_l'])} | {r['best_eng_body_ratio']:.2f} | "
                f"{fmt_f(r['train_pf'])} | "
                f"{int(r['test_trades'])} | {fmt_pct(r['test_winrate'])} | "
                f"{r['test_return_pct']:.2f} | {fmt_f(r['test_pf'])} | "
                f"{r['test_max_dd_pct']:.2f} |\n")
    f.write("\n")

    f.write("### OOS aggregates\n\n")
    f.write("| Run | Trades | Win % | Mean R | Sum P&L $ | PF |\n")
    f.write("|---|---:|---:|---:|---:|---:|\n")
    for agg in (oos_v1_agg, oos_v2_agg):
        f.write(f"| `{agg['variant']}` | {agg['trades']} | "
                f"{agg['win_rate']*100:.1f} | {agg['mean_R']:.2f} | "
                f"{agg['sum_pnl']:.0f} | {fmt_f(agg['profit_factor'])} |\n")
    f.write("\n")

    f.write("---\n\n## 3. Curated basket (ETH-USD + GBPUSD only)\n\n")
    f.write(f"Best v2 variant (`{best_v2['variant']}`) run on just the two consistently profitable instruments:\n\n")
    f.write("| Symbol | Trades | Win % | Return % | Max DD % | PF |\n")
    f.write("|---|---:|---:|---:|---:|---:|\n")
    for _, r in curated_summary.iterrows():
        f.write(f"| {r['symbol']} | {int(r['trades'])} | {r['win_rate']*100:.1f} | "
                f"{r['return_pct']:.2f} | {r['max_dd_pct']:.2f} | {fmt_f(r['profit_factor'])} |\n")
    f.write(f"| **Aggregate** | **{curated_agg['trades']}** | "
            f"**{curated_agg['win_rate']*100:.1f}** | — | — | "
            f"**{fmt_f(curated_agg['profit_factor'])}** |\n\n")

    f.write("---\n\n## 4. Reproducing\n\n")
    f.write("```bash\n")
    f.write("python -m venv .venv\n")
    f.write(".venv/bin/pip install pandas numpy yfinance tabulate\n")
    f.write(".venv/bin/python backtest/experiments.py\n")
    f.write("```\n\n")
    f.write("Output CSVs in `backtest/`:\n")
    f.write("- `variants_summary.csv` / `variants_aggregate.csv`\n")
    f.write("- `walkforward_per_instrument.csv` / `walkforward_oos_summary.csv`\n")
    f.close()


if __name__ == "__main__":
    main()
