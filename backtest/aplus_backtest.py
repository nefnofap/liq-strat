"""
A+ Advanced Liquidity Strategy — Python backtest port.

This is a faithful (but conservative) re-implementation of the Pine Script v6
strategy in `aplus_liquidity_strategy.pine`. It is *not* a tick-level simulator
— it processes bar-by-bar with explicit intrabar fill rules:

    Each bar (long-side; mirrored for shorts):
        1. If low <= stop          -> exit at stop
        2. If not partTaken and high >= partPx -> partial fill at partPx
        3. If high >= tpPx         -> exit remainder at tpPx
        4. If not beMoved and high >= bePx -> move stop to entry
        5. Update chandelier trail on the runner

The order biases the test conservatively: SL is always checked first.

Position sizing: fixed 1% equity at risk per trade.
"""
from __future__ import annotations

import dataclasses as dc
import math
from typing import Optional

import numpy as np
import pandas as pd


# =============================================================================
# Parameters
# =============================================================================
@dc.dataclass
class Params:
    htf_tf: str = "4h"            # higher-timeframe resample rule
    htf_piv_l: int = 5
    ltf_piv_l: int = 2
    eng_body_ratio: float = 1.0
    rr_target: float = 3.0
    be_at_r: float = 1.0
    part_r: float = 2.0
    part_pct: float = 0.50
    sl_buf_atr: float = 0.15
    chand_len: int = 22
    chand_mul: float = 3.0
    poi_expire_bars: int = 50
    risk_per_trade: float = 0.01   # 1% of equity
    initial_equity: float = 10_000.0
    # Sessions in UTC ("HHMM-HHMM")
    london_session: tuple[int, int] = (7, 10)    # 07:00 - 10:00 UTC
    ny_session: tuple[int, int] = (12, 15)       # 12:00 - 15:00 UTC
    asia_block: tuple[int, int] = (0, 6)
    use_london: bool = True
    use_ny: bool = True
    block_asia: bool = True
    # If False, allow trades regardless of session (useful for instruments
    # whose only liquid hours fall outside the FX windows, e.g. crypto-only
    # or pure-equity tests). Set per-instrument.
    enforce_sessions: bool = True


# =============================================================================
# Data helpers
# =============================================================================
def fetch(symbol: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(symbol, period=period, interval=interval,
                     progress=False, auto_adjust=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["open", "high", "low", "close", "volume"]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df.dropna()
    return df


def resample_htf(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    o = df["open"].resample(rule, label="left", closed="left").first()
    h = df["high"].resample(rule, label="left", closed="left").max()
    l = df["low"].resample(rule, label="left", closed="left").min()
    c = df["close"].resample(rule, label="left", closed="left").last()
    htf = pd.concat([o, h, l, c], axis=1).dropna()
    htf.columns = ["open", "high", "low", "close"]
    return htf


def pivots(series_high: pd.Series, series_low: pd.Series, left: int, right: int):
    """Return arrays the same length as input, with NaN except at confirmed
    pivot bars. A pivot is confirmed `right` bars AFTER the pivot bar."""
    n = len(series_high)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    h = series_high.values
    l = series_low.values
    for i in range(left, n - right):
        window_h = h[i - left:i + right + 1]
        window_l = l[i - left:i + right + 1]
        if h[i] == window_h.max() and (window_h == h[i]).sum() == 1:
            # confirmation appears `right` bars later
            ph[i + right] = h[i]
        if l[i] == window_l.min() and (window_l == l[i]).sum() == 1:
            pl[i + right] = l[i]
    return ph, pl


def atr(df: pd.DataFrame, length: int) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(length, min_periods=1).mean()


# =============================================================================
# Strategy state
# =============================================================================
@dc.dataclass
class HtfState:
    bias: int = 0
    chochUp: bool = False
    chochDn: bool = False
    aBull: bool = False
    aBear: bool = False
    swHi: float = float("nan")
    swLo: float = float("nan")
    bearOBhi: float = float("nan")
    bearOBlo: float = float("nan")
    bullOBhi: float = float("nan")
    bullOBlo: float = float("nan")


@dc.dataclass
class POI:
    top: float = float("nan")
    bot: float = float("nan")
    direction: int = 0            # 1 long, -1 short
    born_idx: int = -1
    active: bool = False
    mitigated: bool = False
    sweep_done: bool = False
    sweep_level: float = float("nan")
    sweep_extreme: float = float("nan")


@dc.dataclass
class Position:
    direction: int = 0
    entry: float = float("nan")
    stop: float = float("nan")
    tp: float = float("nan")
    be: float = float("nan")
    part: float = float("nan")
    risk_per_unit: float = float("nan")
    qty: float = 0.0
    qty_remaining: float = 0.0
    be_moved: bool = False
    part_taken: bool = False
    entry_idx: int = -1
    entry_time: Optional[pd.Timestamp] = None


@dc.dataclass
class Trade:
    symbol: str
    direction: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry: float
    stop: float
    tp: float
    avg_exit: float
    qty: float
    pnl: float
    r_multiple: float
    bars_held: int
    exit_reason: str


# =============================================================================
# Per-HTF processing: build a series of per-LTF-bar HTF-state snapshots
# =============================================================================
def build_htf_signals(htf: pd.DataFrame, params: Params):
    """Walk the HTF bars and emit, for each HTF bar's CLOSE time,
    the running HtfState plus any A-Type triggers.

    Returns:
        per_htf_state: dict[Timestamp -> HtfState snapshot AT close]
        per_htf_aBull: dict[Timestamp -> bool]
        per_htf_aBear: dict[Timestamp -> bool]
    """
    ph, pl = pivots(htf["high"], htf["low"], params.htf_piv_l, params.htf_piv_l)
    state = HtfState()
    snapshots = {}
    aBull_at = {}
    aBear_at = {}

    o = htf["open"].values
    c = htf["close"].values
    h = htf["high"].values
    l = htf["low"].values
    times = htf.index

    for i in range(len(htf)):
        # Update OB based on previous CLOSED HTF candle (i.e., bar i-1)
        if i >= 1:
            cO = o[i - 1]; cC = c[i - 1]; cHi = h[i - 1]; cLo = l[i - 1]
            if not math.isnan(cO) and not math.isnan(cC):
                if cC < cO:
                    state.bearOBhi = cHi
                    state.bearOBlo = cLo
                elif cC > cO:
                    state.bullOBhi = cHi
                    state.bullOBlo = cLo

        # New confirmed pivots register at bar i (with their right-shift baked in)
        if not math.isnan(ph[i]):
            state.swHi = ph[i]
        if not math.isnan(pl[i]):
            state.swLo = pl[i]

        # BOS detection on the just-closed HTF bar (use i-1 close to confirm)
        bosUp = False
        bosDn = False
        if i >= 2:
            prev_c = c[i - 1]
            prev_prev_c = c[i - 2]
            if not math.isnan(state.swHi) and prev_c > state.swHi and prev_prev_c <= state.swHi:
                bosUp = True
            if not math.isnan(state.swLo) and prev_c < state.swLo and prev_prev_c >= state.swLo:
                bosDn = True

        aBull = False
        aBear = False
        if bosUp:
            if state.bias == -1:
                state.chochUp = True
                state.chochDn = False
                state.bias = 1
            else:
                if state.chochUp:
                    aBull = True
                    state.chochUp = False
                state.bias = 1
        if bosDn:
            if state.bias == 1:
                state.chochDn = True
                state.chochUp = False
                state.bias = -1
            else:
                if state.chochDn:
                    aBear = True
                    state.chochDn = False
                state.bias = -1

        snapshots[times[i]] = dc.replace(state)
        aBull_at[times[i]] = aBull
        aBear_at[times[i]] = aBear

    return snapshots, aBull_at, aBear_at


# =============================================================================
# Main backtest
# =============================================================================
def in_session(ts: pd.Timestamp, params: Params) -> bool:
    if not params.enforce_sessions:
        return True
    hour = ts.hour
    in_lond = params.london_session[0] <= hour < params.london_session[1]
    in_ny   = params.ny_session[0]     <= hour < params.ny_session[1]
    in_asia = params.asia_block[0]     <= hour < params.asia_block[1]
    sess_ok = ((params.use_london and in_lond) or (params.use_ny and in_ny))
    if params.block_asia and in_asia:
        sess_ok = False
    return sess_ok


def run_backtest(symbol: str, df: pd.DataFrame, params: Params,
                 enforce_sessions: bool = True) -> tuple[list[Trade], pd.Series]:
    """Run the strategy on a single instrument's chart-TF dataframe."""
    p = dc.replace(params, enforce_sessions=enforce_sessions)

    htf = resample_htf(df, p.htf_tf)
    if len(htf) < 30 or len(df) < 100:
        return [], pd.Series([p.initial_equity], index=[df.index[0]])

    htf_snaps, aBull_at, aBear_at = build_htf_signals(htf, p)

    # Map each LTF bar to the most recent CLOSED HTF bar
    # HTF bar at time T closes at T + htf_tf. We want the snapshot whose close
    # is <= current LTF time.
    htf_close_times = htf.index + pd.Timedelta(p.htf_tf)
    htf_lookup = pd.Series(htf.index, index=htf_close_times).sort_index()

    # LTF pivots
    lph, lpl = pivots(df["high"], df["low"], p.ltf_piv_l, p.ltf_piv_l)
    atr14 = atr(df, 14).values
    high_n = df["high"].rolling(p.chand_len).max().values
    low_n  = df["low"].rolling(p.chand_len).min().values
    atr_n  = atr(df, p.chand_len).values

    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    idx = df.index

    poi = POI()
    pos = Position()
    ltf_last_hi = float("nan")
    ltf_last_lo = float("nan")

    equity = p.initial_equity
    equity_curve = []
    trades: list[Trade] = []

    def close_position(exit_price: float, exit_idx: int, reason: str,
                       qty_close: Optional[float] = None) -> None:
        nonlocal equity, pos
        if pos.direction == 0:
            return
        q = pos.qty_remaining if qty_close is None else qty_close
        if q <= 0:
            return
        pnl = (exit_price - pos.entry) * q * pos.direction
        equity += pnl
        pos.qty_remaining -= q
        # If fully closed, record trade
        is_full_close = pos.qty_remaining <= 1e-9
        if is_full_close:
            # Compute realized R for the whole position (approximation:
            # weight partial + remainder by qty share).
            r_mult = 0.0
            # Recompute using running totals attached to position
            r_mult = pos._realized_pnl_total / (pos.risk_per_unit * pos.qty) \
                     if pos.risk_per_unit > 0 and pos.qty > 0 else 0.0
            trades.append(Trade(
                symbol=symbol,
                direction=pos.direction,
                entry_time=pos.entry_time,
                exit_time=idx[exit_idx],
                entry=pos.entry,
                stop=pos.stop,
                tp=pos.tp,
                avg_exit=pos._weighted_exit_sum / pos.qty if pos.qty > 0 else exit_price,
                qty=pos.qty,
                pnl=pos._realized_pnl_total,
                r_multiple=r_mult,
                bars_held=exit_idx - pos.entry_idx,
                exit_reason=reason,
            ))
            pos = Position()
        # else partial — keep tracking

    # Inject helper attrs we maintain manually on Position
    def open_position(direction: int, entry_price: float, stop_price: float,
                      tp_price: float, be_price: float, part_price: float,
                      bar_idx: int) -> None:
        nonlocal pos, equity
        risk_per_unit = abs(entry_price - stop_price)
        if risk_per_unit <= 0:
            return
        risk_dollars = equity * p.risk_per_trade
        qty = risk_dollars / risk_per_unit
        pos = Position(
            direction=direction,
            entry=entry_price,
            stop=stop_price,
            tp=tp_price,
            be=be_price,
            part=part_price,
            risk_per_unit=risk_per_unit,
            qty=qty,
            qty_remaining=qty,
            be_moved=False,
            part_taken=False,
            entry_idx=bar_idx,
            entry_time=idx[bar_idx],
        )
        # internal accumulators (added dynamically — Position is a dataclass)
        pos._realized_pnl_total = 0.0
        pos._weighted_exit_sum = 0.0

    def realize_exit(exit_price: float, exit_idx: int, reason: str,
                     qty_close: Optional[float] = None) -> None:
        nonlocal equity, pos
        if pos.direction == 0:
            return
        q = pos.qty_remaining if qty_close is None else qty_close
        q = min(q, pos.qty_remaining)
        if q <= 0:
            return
        pnl = (exit_price - pos.entry) * q * pos.direction
        equity += pnl
        pos._realized_pnl_total += pnl
        pos._weighted_exit_sum += exit_price * q
        pos.qty_remaining -= q
        if pos.qty_remaining <= 1e-9:
            r_per_unit = pos.risk_per_unit
            r_mult = (pos._realized_pnl_total / (r_per_unit * pos.qty)) if r_per_unit > 0 and pos.qty > 0 else 0.0
            avg_exit = pos._weighted_exit_sum / pos.qty if pos.qty > 0 else exit_price
            trades.append(Trade(
                symbol=symbol,
                direction=pos.direction,
                entry_time=pos.entry_time,
                exit_time=idx[exit_idx],
                entry=pos.entry,
                stop=pos.stop,
                tp=pos.tp,
                avg_exit=avg_exit,
                qty=pos.qty,
                pnl=pos._realized_pnl_total,
                r_multiple=r_mult,
                bars_held=exit_idx - pos.entry_idx,
                exit_reason=reason,
            ))
            pos = Position()

    # Pre-compute, for each HTF bar, A-Type flags + close time, all aligned to
    # htf.index order. Use direct timestamp comparison (avoids asi8 unit-mismatch
    # pitfalls when LTF and HTF indexes have different datetime resolutions).
    htf_snap_keys = list(htf.index)
    htf_aBull_arr = np.array([aBull_at[t] for t in htf_snap_keys], dtype=bool)
    htf_aBear_arr = np.array([aBear_at[t] for t in htf_snap_keys], dtype=bool)
    htf_close_ts  = htf.index + pd.Timedelta(p.htf_tf)
    # Normalize both to ns int64 in a unit-safe way
    htf_close_ns = htf_close_ts.astype('datetime64[ns, UTC]').asi8
    ltf_ts_ns    = idx.astype('datetime64[ns, UTC]').asi8

    for i in range(len(df)):
        # ----- Process any HTF triggers whose close time falls in (prev_ts, ts] -----
        prev_ns = ltf_ts_ns[i - 1] if i > 0 else (ltf_ts_ns[i] - 1)
        cur_ns  = ltf_ts_ns[i]
        mask = (htf_close_ns > prev_ns) & (htf_close_ns <= cur_ns)
        if mask.any():
            for j in np.where(mask)[0]:
                if htf_aBull_arr[j] and not pos.direction:
                    snap = htf_snaps[htf_snap_keys[j]]
                    if not math.isnan(snap.bearOBhi) and not math.isnan(snap.bearOBlo):
                        poi = POI(top=snap.bearOBhi, bot=snap.bearOBlo,
                                  direction=1, born_idx=i, active=True)
                if htf_aBear_arr[j] and not pos.direction:
                    snap = htf_snaps[htf_snap_keys[j]]
                    if not math.isnan(snap.bullOBhi) and not math.isnan(snap.bullOBlo):
                        poi = POI(top=snap.bullOBhi, bot=snap.bullOBlo,
                                  direction=-1, born_idx=i, active=True)
        ts = idx[i]

        # ----- Update LTF pivot memory -----
        if not math.isnan(lph[i]):
            ltf_last_hi = lph[i]
        if not math.isnan(lpl[i]):
            ltf_last_lo = lpl[i]

        # ----- Engineered liquidity capture -----
        if poi.active and not poi.sweep_done:
            if poi.direction == 1 and not math.isnan(lpl[i]) and lpl[i] > poi.top:
                poi.sweep_level = lpl[i]
            if poi.direction == -1 and not math.isnan(lph[i]) and lph[i] < poi.bot:
                poi.sweep_level = lph[i]

        # ----- POI mitigation + sweep (intrabar) -----
        if poi.active and not poi.mitigated:
            if poi.direction == 1:
                if l[i] <= poi.top and l[i] >= poi.bot:
                    poi.mitigated = True
                    poi.sweep_extreme = l[i]
                    if not math.isnan(poi.sweep_level) and l[i] < poi.sweep_level:
                        poi.sweep_done = True
                    elif math.isnan(poi.sweep_level):
                        poi.sweep_done = True
            elif poi.direction == -1:
                if h[i] >= poi.bot and h[i] <= poi.top:
                    poi.mitigated = True
                    poi.sweep_extreme = h[i]
                    if not math.isnan(poi.sweep_level) and h[i] > poi.sweep_level:
                        poi.sweep_done = True
                    elif math.isnan(poi.sweep_level):
                        poi.sweep_done = True

        # Expire stale POI
        if poi.active and not poi.mitigated and (i - poi.born_idx) > p.poi_expire_bars:
            poi = POI()

        # ----- Manage existing position FIRST (so we don't open + manage in same bar) -----
        if pos.direction != 0:
            d = pos.direction
            # 1) Stop hit?
            if d == 1 and l[i] <= pos.stop:
                realize_exit(pos.stop, i, "SL")
            elif d == -1 and h[i] >= pos.stop:
                realize_exit(pos.stop, i, "SL")
            else:
                # 2) Partial fill?
                if not pos.part_taken:
                    if d == 1 and h[i] >= pos.part:
                        realize_exit(pos.part, i, "PARTIAL", qty_close=pos.qty * p.part_pct)
                        if pos.direction != 0:
                            pos.part_taken = True
                    elif d == -1 and l[i] <= pos.part:
                        realize_exit(pos.part, i, "PARTIAL", qty_close=pos.qty * p.part_pct)
                        if pos.direction != 0:
                            pos.part_taken = True
                # 3) TP hit on remainder?
                if pos.direction != 0:
                    if d == 1 and h[i] >= pos.tp:
                        realize_exit(pos.tp, i, "TP")
                    elif d == -1 and l[i] <= pos.tp:
                        realize_exit(pos.tp, i, "TP")
                # 4) BE shift
                if pos.direction != 0 and not pos.be_moved:
                    if d == 1 and h[i] >= pos.be:
                        pos.stop = max(pos.stop, pos.entry)
                        pos.be_moved = True
                    elif d == -1 and l[i] <= pos.be:
                        pos.stop = min(pos.stop, pos.entry)
                        pos.be_moved = True
                # 5) Chandelier trail
                if pos.direction != 0 and (pos.be_moved or pos.part_taken):
                    if not math.isnan(high_n[i]) and not math.isnan(atr_n[i]):
                        if d == 1:
                            chand = high_n[i] - atr_n[i] * p.chand_mul
                            pos.stop = max(pos.stop, chand)
                        else:
                            chand = low_n[i] + atr_n[i] * p.chand_mul
                            pos.stop = min(pos.stop, chand)

        # ----- Entry checks (only when flat) -----
        if pos.direction == 0 and poi.active and poi.mitigated and poi.sweep_done:
            if not in_session(ts, p):
                pass
            else:
                # Engulfing pattern + LTF CHoCH
                if i >= 1:
                    prev_body = abs(c[i - 1] - o[i - 1])
                    curr_body = abs(c[i] - o[i])
                    bull_engulf = (c[i] > o[i] and c[i - 1] < o[i - 1]
                                   and c[i] >= o[i - 1] and o[i] <= c[i - 1]
                                   and curr_body >= prev_body * p.eng_body_ratio)
                    bear_engulf = (c[i] < o[i] and c[i - 1] > o[i - 1]
                                   and c[i] <= o[i - 1] and o[i] >= c[i - 1]
                                   and curr_body >= prev_body * p.eng_body_ratio)
                    chochUp = (poi.direction == 1 and not math.isnan(ltf_last_hi)
                               and c[i] > ltf_last_hi and c[i - 1] <= ltf_last_hi)
                    chochDn = (poi.direction == -1 and not math.isnan(ltf_last_lo)
                               and c[i] < ltf_last_lo and c[i - 1] >= ltf_last_lo)
                    if poi.direction == 1 and chochUp and bull_engulf:
                        anchor = min(l[i], poi.sweep_extreme) if not math.isnan(poi.sweep_extreme) else l[i]
                        atr_v = atr14[i] if not math.isnan(atr14[i]) else 0.0
                        stop_px = anchor - atr_v * p.sl_buf_atr
                        risk = c[i] - stop_px
                        if risk > 0:
                            tp_px = c[i] + risk * p.rr_target
                            be_px = c[i] + risk * p.be_at_r
                            part_px = c[i] + risk * p.part_r
                            open_position(1, c[i], stop_px, tp_px, be_px, part_px, i)
                            poi = POI()  # consume
                    elif poi.direction == -1 and chochDn and bear_engulf:
                        anchor = max(h[i], poi.sweep_extreme) if not math.isnan(poi.sweep_extreme) else h[i]
                        atr_v = atr14[i] if not math.isnan(atr14[i]) else 0.0
                        stop_px = anchor + atr_v * p.sl_buf_atr
                        risk = stop_px - c[i]
                        if risk > 0:
                            tp_px = c[i] - risk * p.rr_target
                            be_px = c[i] - risk * p.be_at_r
                            part_px = c[i] - risk * p.part_r
                            open_position(-1, c[i], stop_px, tp_px, be_px, part_px, i)
                            poi = POI()  # consume

        equity_curve.append(equity + (pos._realized_pnl_total if pos.direction != 0 else 0))

    # Force-close any open position at last bar
    if pos.direction != 0:
        realize_exit(c[-1], len(df) - 1, "EOD")

    eq = pd.Series(equity_curve, index=idx)
    return trades, eq


# =============================================================================
# Metrics
# =============================================================================
def metrics(trades: list[Trade], equity_curve: pd.Series, params: Params) -> dict:
    n = len(trades)
    if n == 0:
        return dict(trades=0, win_rate=float("nan"), avg_R=float("nan"),
                    total_pnl=0.0, return_pct=0.0, max_dd_pct=0.0,
                    profit_factor=float("nan"))
    pnls = np.array([t.pnl for t in trades])
    wins = pnls > 0
    win_rate = wins.mean()
    avg_R = np.mean([t.r_multiple for t in trades])
    total_pnl = pnls.sum()
    final_eq = equity_curve.iloc[-1] if len(equity_curve) else params.initial_equity
    ret_pct = (final_eq / params.initial_equity - 1.0) * 100
    # Max drawdown on equity curve
    peak = equity_curve.cummax()
    dd = (equity_curve - peak) / peak
    max_dd_pct = dd.min() * 100 if len(dd) else 0.0
    gross_win = pnls[pnls > 0].sum()
    gross_loss = -pnls[pnls < 0].sum()
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")
    return dict(
        trades=n,
        win_rate=win_rate,
        avg_R=avg_R,
        total_pnl=total_pnl,
        return_pct=ret_pct,
        max_dd_pct=max_dd_pct,
        profit_factor=pf,
    )


# =============================================================================
# Driver
# =============================================================================
def run_basket(basket: list[dict], period: str, interval: str,
               params: Params) -> tuple[pd.DataFrame, dict]:
    rows = []
    all_trades = {}
    for spec in basket:
        sym = spec["symbol"]
        enforce = spec.get("enforce_sessions", True)
        print(f"\n=== {sym}  (sessions={'on' if enforce else 'off'}) ===", flush=True)
        df = fetch(sym, period=period, interval=interval)
        if df.empty:
            print(f"  no data")
            rows.append({"symbol": sym, **{k: float('nan') for k in
                ["trades","win_rate","avg_R","total_pnl","return_pct","max_dd_pct","profit_factor"]}})
            all_trades[sym] = []
            continue
        print(f"  bars: {len(df)}  range: {df.index[0]} -> {df.index[-1]}")
        trades, eq = run_backtest(sym, df, params, enforce_sessions=enforce)
        m = metrics(trades, eq, params)
        print(f"  trades: {m['trades']}  win%: {m['win_rate']*100 if not math.isnan(m['win_rate']) else float('nan'):.1f}"
              f"  avgR: {m['avg_R']:.2f}  ret%: {m['return_pct']:.2f}"
              f"  maxDD%: {m['max_dd_pct']:.2f}  PF: {m['profit_factor']:.2f}")
        rows.append({"symbol": sym, **m})
        all_trades[sym] = trades
    df_summary = pd.DataFrame(rows)
    return df_summary, all_trades


if __name__ == "__main__":
    params = Params(
        htf_tf="4h",
        htf_piv_l=5,
        ltf_piv_l=2,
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
    )

    BASKET = [
        # FX majors: full session filter applies
        {"symbol": "EURUSD=X", "enforce_sessions": True},
        {"symbol": "GBPUSD=X", "enforce_sessions": True},
        {"symbol": "JPY=X",    "enforce_sessions": True},   # USD/JPY on Yahoo
        # Crypto 24/7: keep session filter so we sample only liquid hours
        {"symbol": "BTC-USD",  "enforce_sessions": True},
        {"symbol": "ETH-USD",  "enforce_sessions": True},
        # Gold futures
        {"symbol": "GC=F",     "enforce_sessions": True},
    ]

    summary, all_trades = run_basket(BASKET, period="720d", interval="1h", params=params)

    # Aggregate
    print("\n========== AGGREGATE ==========")
    agg_trades = [t for ts in all_trades.values() for t in ts]
    if agg_trades:
        pnls = np.array([t.pnl for t in agg_trades])
        Rs = np.array([t.r_multiple for t in agg_trades])
        wins = (pnls > 0).mean() * 100
        print(f"Total trades : {len(agg_trades)}")
        print(f"Aggregate win%: {wins:.1f}")
        print(f"Mean R       : {Rs.mean():.2f}")
        print(f"Median R     : {np.median(Rs):.2f}")
        print(f"Sum P&L $    : {pnls.sum():.2f}")
        gw = pnls[pnls > 0].sum()
        gl = -pnls[pnls < 0].sum()
        pf = gw / gl if gl > 0 else float("inf")
        print(f"Profit factor: {pf:.2f}")
    else:
        print("No trades generated across the basket.")

    print("\n========== PER-SYMBOL ==========")
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(summary.to_string(index=False))

    # Export trades CSV
    if agg_trades:
        out = pd.DataFrame([dc.asdict(t) for t in agg_trades])
        out.to_csv("backtest/trades.csv", index=False)
        print(f"\nWrote backtest/trades.csv ({len(out)} rows)")
    summary.to_csv("backtest/summary.csv", index=False)
    print("Wrote backtest/summary.csv")
