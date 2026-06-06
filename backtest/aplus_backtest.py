"""
A+ Advanced Liquidity Strategy — Python backtest engine.

Faithful (but conservative) port of the Pine v6 strategy. Single-bar fill rules:

    Each bar (long-side; mirrored for shorts):
        1. If low <= stop          -> exit at stop (full or partial remainder)
        2. If not partTaken and high >= partPx -> partial fill at partPx
        3. If high >= tpPx         -> exit remainder at tpPx
        4. If not beMoved and high >= bePx -> move stop to entry
        5. Update chandelier trail on the runner

`target_mode` controls what risk-management features are active:

    "fixed"   -> SL + TP only (no partial, no BE, no trail)
    "be"      -> SL + TP + BE shift @ be_at_r
    "partial" -> SL + TP + partial @ part_r + BE shift
    "full"    -> current behavior: BE + partial + chandelier trail

`regime_filter` (HTF EMA gate) optionally blocks counter-trend signals.
"""
from __future__ import annotations

import dataclasses as dc
import math
import os
import pickle
from typing import Optional

import numpy as np
import pandas as pd


# =============================================================================
# Parameters
# =============================================================================
@dc.dataclass
class Params:
    htf_tf: str = "4h"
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
    risk_per_trade: float = 0.01
    initial_equity: float = 10_000.0

    # Sessions (UTC)
    london_session: tuple = (7, 10)
    ny_session: tuple = (12, 15)
    asia_block: tuple = (0, 6)
    use_london: bool = True
    use_ny: bool = True
    block_asia: bool = True
    enforce_sessions: bool = True

    # Risk model variant
    target_mode: str = "full"   # "fixed" | "be" | "partial" | "full"

    # HTF regime filter
    regime_filter: bool = False
    regime_ema_len: int = 50


# =============================================================================
# Data fetch + cache
# =============================================================================
_CACHE_DIR = os.path.join(os.path.dirname(__file__), "_data_cache")


def fetch(symbol: str, period: str, interval: str, use_cache: bool = True) -> pd.DataFrame:
    os.makedirs(_CACHE_DIR, exist_ok=True)
    key = f"{symbol.replace('=','_').replace('^','I_')}_{period}_{interval}.pkl"
    path = os.path.join(_CACHE_DIR, key)
    if use_cache and os.path.exists(path):
        return pickle.load(open(path, "rb"))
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
    pickle.dump(df, open(path, "wb"))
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
    n = len(series_high)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    h = series_high.values
    l = series_low.values
    for i in range(left, n - right):
        wh = h[i - left:i + right + 1]
        wl = l[i - left:i + right + 1]
        if h[i] == wh.max() and (wh == h[i]).sum() == 1:
            ph[i + right] = h[i]
        if l[i] == wl.min() and (wl == l[i]).sum() == 1:
            pl[i + right] = l[i]
    return ph, pl


def atr(df: pd.DataFrame, length: int) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(length, min_periods=1).mean()


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


# =============================================================================
# State
# =============================================================================
@dc.dataclass
class HtfState:
    bias: int = 0
    chochUp: bool = False
    chochDn: bool = False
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
    direction: int = 0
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
    realized_pnl_total: float = 0.0
    weighted_exit_sum: float = 0.0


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
# HTF signal builder
# =============================================================================
def build_htf_signals(htf: pd.DataFrame, params: Params):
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
        if i >= 1:
            cO = o[i - 1]; cC = c[i - 1]; cHi = h[i - 1]; cLo = l[i - 1]
            if not math.isnan(cO) and not math.isnan(cC):
                if cC < cO:
                    state.bearOBhi = cHi
                    state.bearOBlo = cLo
                elif cC > cO:
                    state.bullOBhi = cHi
                    state.bullOBlo = cLo

        if not math.isnan(ph[i]):
            state.swHi = ph[i]
        if not math.isnan(pl[i]):
            state.swLo = pl[i]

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
# Session
# =============================================================================
def in_session(hour: int, p: Params) -> bool:
    if not p.enforce_sessions:
        return True
    in_lond = p.london_session[0] <= hour < p.london_session[1]
    in_ny   = p.ny_session[0]     <= hour < p.ny_session[1]
    in_asia = p.asia_block[0]     <= hour < p.asia_block[1]
    sess_ok = ((p.use_london and in_lond) or (p.use_ny and in_ny))
    if p.block_asia and in_asia:
        sess_ok = False
    return sess_ok


# =============================================================================
# Backtest core
# =============================================================================
def run_backtest(symbol: str, df: pd.DataFrame, params: Params):
    p = params
    if len(df) < 100:
        return [], pd.Series([p.initial_equity], index=df.index[:1] if len(df) else pd.DatetimeIndex([], tz="UTC"))

    htf = resample_htf(df, p.htf_tf)
    if len(htf) < 30:
        return [], pd.Series([p.initial_equity], index=df.index[:1])

    htf_snaps, aBull_at, aBear_at = build_htf_signals(htf, p)

    htf_ema = ema(htf["close"], p.regime_ema_len) if p.regime_filter else None
    htf_close = htf["close"]
    htf_close_ts = htf.index + pd.Timedelta(p.htf_tf)
    htf_close_ns = htf_close_ts.astype("datetime64[ns, UTC]").asi8

    htf_snap_keys = list(htf.index)
    htf_aBull_arr = np.array([aBull_at[t] for t in htf_snap_keys], dtype=bool)
    htf_aBear_arr = np.array([aBear_at[t] for t in htf_snap_keys], dtype=bool)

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
    ltf_ts_ns = idx.astype("datetime64[ns, UTC]").asi8
    ltf_hours = idx.hour.values

    poi = POI()
    pos = Position()
    ltf_last_hi = float("nan")
    ltf_last_lo = float("nan")

    equity = p.initial_equity
    equity_curve = np.empty(len(df))
    trades = []

    use_be     = p.target_mode in ("be", "partial", "full")
    use_partial = p.target_mode in ("partial", "full")
    use_trail  = p.target_mode == "full"

    def realize_exit(exit_price, exit_idx, reason, qty_close=None):
        nonlocal equity, pos
        if pos.direction == 0:
            return
        q = pos.qty_remaining if qty_close is None else qty_close
        q = min(q, pos.qty_remaining)
        if q <= 0:
            return
        pnl = (exit_price - pos.entry) * q * pos.direction
        equity += pnl
        pos.realized_pnl_total += pnl
        pos.weighted_exit_sum += exit_price * q
        pos.qty_remaining -= q
        if pos.qty_remaining <= 1e-9:
            r_per_unit = pos.risk_per_unit
            r_mult = (pos.realized_pnl_total / (r_per_unit * pos.qty)) if r_per_unit > 0 and pos.qty > 0 else 0.0
            avg_exit = pos.weighted_exit_sum / pos.qty if pos.qty > 0 else exit_price
            trades.append(Trade(
                symbol=symbol, direction=pos.direction,
                entry_time=pos.entry_time, exit_time=idx[exit_idx],
                entry=pos.entry, stop=pos.stop, tp=pos.tp,
                avg_exit=avg_exit, qty=pos.qty,
                pnl=pos.realized_pnl_total, r_multiple=r_mult,
                bars_held=exit_idx - pos.entry_idx, exit_reason=reason,
            ))
            pos = Position()

    def open_position(direction, entry_price, stop_price, tp_price, be_price, part_price, bar_idx):
        nonlocal pos
        risk_per_unit = abs(entry_price - stop_price)
        if risk_per_unit <= 0:
            return
        risk_dollars = equity * p.risk_per_trade
        qty = risk_dollars / risk_per_unit
        pos = Position(
            direction=direction, entry=entry_price, stop=stop_price,
            tp=tp_price, be=be_price, part=part_price,
            risk_per_unit=risk_per_unit, qty=qty, qty_remaining=qty,
            entry_idx=bar_idx, entry_time=idx[bar_idx],
        )

    def htf_regime_at(ltf_ns):
        if not p.regime_filter or htf_ema is None:
            return 0
        j = int(np.searchsorted(htf_close_ns, ltf_ns, side="right")) - 1
        if j < 0:
            return 0
        cval = htf_close.iloc[j]
        eval_ = htf_ema.iloc[j]
        if math.isnan(cval) or math.isnan(eval_):
            return 0
        if cval > eval_:
            return 1
        if cval < eval_:
            return -1
        return 0

    for i in range(len(df)):
        ltf_ns = ltf_ts_ns[i]
        prev_ns = ltf_ts_ns[i - 1] if i > 0 else (ltf_ns - 1)

        mask = (htf_close_ns > prev_ns) & (htf_close_ns <= ltf_ns)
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

        if not math.isnan(lph[i]):
            ltf_last_hi = lph[i]
        if not math.isnan(lpl[i]):
            ltf_last_lo = lpl[i]

        if poi.active and not poi.sweep_done:
            if poi.direction == 1 and not math.isnan(lpl[i]) and lpl[i] > poi.top:
                poi.sweep_level = lpl[i]
            if poi.direction == -1 and not math.isnan(lph[i]) and lph[i] < poi.bot:
                poi.sweep_level = lph[i]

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

        if poi.active and not poi.mitigated and (i - poi.born_idx) > p.poi_expire_bars:
            poi = POI()

        if pos.direction != 0:
            d = pos.direction
            if d == 1 and l[i] <= pos.stop:
                realize_exit(pos.stop, i, "SL")
            elif d == -1 and h[i] >= pos.stop:
                realize_exit(pos.stop, i, "SL")
            else:
                if use_partial and not pos.part_taken:
                    if d == 1 and h[i] >= pos.part:
                        realize_exit(pos.part, i, "PARTIAL", qty_close=pos.qty * p.part_pct)
                        if pos.direction != 0:
                            pos.part_taken = True
                    elif d == -1 and l[i] <= pos.part:
                        realize_exit(pos.part, i, "PARTIAL", qty_close=pos.qty * p.part_pct)
                        if pos.direction != 0:
                            pos.part_taken = True
                if pos.direction != 0:
                    if d == 1 and h[i] >= pos.tp:
                        realize_exit(pos.tp, i, "TP")
                    elif d == -1 and l[i] <= pos.tp:
                        realize_exit(pos.tp, i, "TP")
                if use_be and pos.direction != 0 and not pos.be_moved:
                    if d == 1 and h[i] >= pos.be:
                        pos.stop = max(pos.stop, pos.entry)
                        pos.be_moved = True
                    elif d == -1 and l[i] <= pos.be:
                        pos.stop = min(pos.stop, pos.entry)
                        pos.be_moved = True
                if use_trail and pos.direction != 0 and (pos.be_moved or pos.part_taken):
                    if not math.isnan(high_n[i]) and not math.isnan(atr_n[i]):
                        if d == 1:
                            chand = high_n[i] - atr_n[i] * p.chand_mul
                            pos.stop = max(pos.stop, chand)
                        else:
                            chand = low_n[i] + atr_n[i] * p.chand_mul
                            pos.stop = min(pos.stop, chand)

        if pos.direction == 0 and poi.active and poi.mitigated and poi.sweep_done:
            if in_session(int(ltf_hours[i]), p) and i >= 1:
                regime = htf_regime_at(ltf_ns) if p.regime_filter else 0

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

                long_ok  = poi.direction ==  1 and chochUp and bull_engulf
                short_ok = poi.direction == -1 and chochDn and bear_engulf
                if p.regime_filter:
                    if long_ok and regime != 1:
                        long_ok = False
                    if short_ok and regime != -1:
                        short_ok = False

                if long_ok:
                    anchor = min(l[i], poi.sweep_extreme) if not math.isnan(poi.sweep_extreme) else l[i]
                    atr_v = atr14[i] if not math.isnan(atr14[i]) else 0.0
                    stop_px = anchor - atr_v * p.sl_buf_atr
                    risk = c[i] - stop_px
                    if risk > 0:
                        tp_px = c[i] + risk * p.rr_target
                        be_px = c[i] + risk * p.be_at_r
                        part_px = c[i] + risk * p.part_r
                        open_position(1, c[i], stop_px, tp_px, be_px, part_px, i)
                        poi = POI()
                elif short_ok:
                    anchor = max(h[i], poi.sweep_extreme) if not math.isnan(poi.sweep_extreme) else h[i]
                    atr_v = atr14[i] if not math.isnan(atr14[i]) else 0.0
                    stop_px = anchor + atr_v * p.sl_buf_atr
                    risk = stop_px - c[i]
                    if risk > 0:
                        tp_px = c[i] - risk * p.rr_target
                        be_px = c[i] - risk * p.be_at_r
                        part_px = c[i] - risk * p.part_r
                        open_position(-1, c[i], stop_px, tp_px, be_px, part_px, i)
                        poi = POI()

        equity_curve[i] = equity + (pos.realized_pnl_total if pos.direction != 0 else 0)

    if pos.direction != 0:
        realize_exit(c[-1], len(df) - 1, "EOD")

    eq = pd.Series(equity_curve, index=idx)
    return trades, eq


# =============================================================================
# Metrics + helpers
# =============================================================================
def metrics(trades, equity_curve, params):
    n = len(trades)
    if n == 0:
        return dict(trades=0, win_rate=float("nan"), avg_R=float("nan"),
                    total_pnl=0.0, return_pct=0.0, max_dd_pct=0.0,
                    profit_factor=float("nan"))
    pnls = np.array([t.pnl for t in trades])
    win_rate = (pnls > 0).mean()
    avg_R = float(np.mean([t.r_multiple for t in trades]))
    total_pnl = float(pnls.sum())
    final_eq = equity_curve.iloc[-1] if len(equity_curve) else params.initial_equity
    ret_pct = (final_eq / params.initial_equity - 1.0) * 100
    peak = equity_curve.cummax()
    dd = (equity_curve - peak) / peak
    max_dd_pct = float(dd.min() * 100) if len(dd) else 0.0
    gw = float(pnls[pnls > 0].sum())
    gl = float(-pnls[pnls < 0].sum())
    pf = (gw / gl) if gl > 0 else float("inf")
    return dict(trades=n, win_rate=win_rate, avg_R=avg_R, total_pnl=total_pnl,
                return_pct=ret_pct, max_dd_pct=max_dd_pct, profit_factor=pf)


DEFAULT_BASKET = [
    {"symbol": "EURUSD=X"},
    {"symbol": "GBPUSD=X"},
    {"symbol": "JPY=X"},
    {"symbol": "BTC-USD"},
    {"symbol": "ETH-USD"},
    {"symbol": "GC=F"},
]


def fetch_basket(basket=DEFAULT_BASKET, period: str = "720d", interval: str = "1h"):
    out = {}
    for spec in basket:
        sym = spec["symbol"]
        df = fetch(sym, period=period, interval=interval)
        if df.empty:
            print(f"  ! no data for {sym}")
            continue
        out[sym] = df
    return out


def run_basket(data, params, label: str = ""):
    rows = []
    all_trades = {}
    for sym, df in data.items():
        trades, eq = run_backtest(sym, df, params)
        m = metrics(trades, eq, params)
        rows.append({"symbol": sym, **m})
        all_trades[sym] = trades
    summary = pd.DataFrame(rows)
    if label:
        summary.insert(0, "variant", label)
    return summary, all_trades


def aggregate(all_trades, label: str = ""):
    pnls = []
    Rs = []
    for ts in all_trades.values():
        for t in ts:
            pnls.append(t.pnl)
            Rs.append(t.r_multiple)
    if not pnls:
        return dict(variant=label, trades=0, win_rate=float("nan"),
                    mean_R=float("nan"), median_R=float("nan"),
                    sum_pnl=0.0, profit_factor=float("nan"))
    pnls_a = np.array(pnls)
    gw = pnls_a[pnls_a > 0].sum()
    gl = -pnls_a[pnls_a < 0].sum()
    return dict(
        variant=label,
        trades=len(pnls),
        win_rate=float((pnls_a > 0).mean()),
        mean_R=float(np.mean(Rs)),
        median_R=float(np.median(Rs)),
        sum_pnl=float(pnls_a.sum()),
        profit_factor=(gw / gl) if gl > 0 else float("inf"),
    )


if __name__ == "__main__":
    print("Loading basket...")
    data = fetch_basket()
    print(f"Loaded {len(data)} instruments")
    p = Params()
    summary, all_trades = run_basket(data, p, label="V0_baseline")
    print(summary.to_string(index=False))
    print(aggregate(all_trades, "V0_baseline"))
