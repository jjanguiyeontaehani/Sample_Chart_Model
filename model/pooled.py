"""Pooled multi-symbol universe for the risk layer (opt-in; nothing here changes model/risk.py defaults).

* ``UNIVERSE``: the original 4 symbols + 51 liquid US large caps across sectors + 9 major ETFs, all with Alpaca SIP
  1h history since 2016-01 (``python -m data.fetch_alpaca --symbols ... --out data/alpaca``, adjustment=all,
  09:30-anchored bars). Excluded on purpose: dual-class/dotted tickers (BRK.B), and names with a ticker change or a
  listing after 2016 (e.g. FB->META is kept only because Alpaca serves the full history under META; checked by the quality
  table returned by ``align_universe`` / ``python scripts/pooled_exp.py quality``).
* ``align_universe``: puts every symbol on one bar grid (the reference symbol's bars). A missing bar on the grid is
  filled with a flat bar at the previous close (zero return, zero volume) and counted; bars not on the grid are
  dropped and counted. Symbols starting more than ``max_late_days`` after the grid start, or with too many missing
  bars, are dropped (returned in ``dropped``) rather than padded (padding a long pre-listing stretch would create
  fake zero-vol training rows).
* Per-symbol labelling (owner's request: every label uses that symbol's own train-split statistics):
  ``regime_thresholds`` (log-RV terciles), ``barrier_sigma`` + ``barrier_labels`` (vol-scaled triple barrier
  ``k * sigma_symbol * sqrt(h)`` via ``labels.triple_barrier_labels``); ``mode='global'`` pools the train rows of
  all symbols instead (ablation). Target / feature normalisation live in ``risk.VolForecaster``
  (``target_norm`` / ``feat_norm``) and market commonality features in ``risk.commonality_features``.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.append(ROOT)

ORIG = ['AAPL', 'GOOGL', 'QQQ', 'TQQQ']
SECTORS = {
    'tech': ['MSFT', 'AMZN', 'NVDA', 'META', 'AVGO', 'ORCL', 'ADBE', 'CRM', 'CSCO', 'INTC', 'AMD', 'QCOM', 'TXN'],
    'comm': ['NFLX', 'DIS', 'CMCSA', 'VZ', 'T'],
    'fin': ['JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'V', 'MA', 'AXP'],
    'health': ['JNJ', 'UNH', 'PFE', 'MRK', 'ABBV', 'LLY', 'TMO', 'ABT'],
    'staples': ['WMT', 'PG', 'KO', 'PEP', 'COST'],
    'discretionary': ['HD', 'MCD', 'NKE', 'SBUX'],
    'energy_ind': ['XOM', 'CVX', 'CAT', 'BA', 'HON', 'UNP', 'LMT'],
    'etf': ['SPY', 'IWM', 'XLK', 'XLF', 'XLE', 'XLV', 'XLY', 'TLT', 'GLD'],
}
UNIVERSE = ORIG + [s for v in SECTORS.values() for s in v]


def _labels_module():
    name = '_pooled_labels'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                         'labels.py'))
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return sys.modules[name]


# ================================================================================================ data
def load_raw(sym: str, data_dir: str) -> pd.DataFrame:
    f = sorted(glob.glob(os.path.join(data_dir, f'{sym}_1h_alpaca_*.csv')))
    if not f:
        raise FileNotFoundError(f'{sym}: no {sym}_1h_alpaca_*.csv in {data_dir}')
    df = pd.read_csv(f[-1], usecols=['Date', 'open', 'high', 'low', 'close', 'volume'])
    df['Date'] = pd.to_datetime(df['Date'])
    return df


def _ny_day(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(dates)).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.date.values


def quality_row(sym: str, df: pd.DataFrame, grid: pd.DatetimeIndex) -> dict:
    day = _ny_day(df['Date'])
    bpd = pd.Series(day).value_counts()
    gday = _ny_day(pd.Series(grid))
    gdays = set(gday[(pd.Series(grid) >= df['Date'].iloc[0]).values])
    on = pd.Index(df['Date']).isin(grid)
    after = grid[grid >= df['Date'].iloc[0]]
    return {'symbol': sym, 'rows': len(df), 'first': str(df['Date'].iloc[0]), 'last': str(df['Date'].iloc[-1]),
            'days': int(len(bpd)), 'bars_per_day_med': float(bpd.median()), 'days_lt4_bars': int((bpd < 4).sum()),
            'missing_days_vs_grid': int(len(gdays - set(day))), 'dup_ts': int(df['Date'].duplicated().sum()),
            'nan_cells': int(df[['open', 'high', 'low', 'close', 'volume']].isna().sum().sum()),
            'nonpos_price': int((df[['open', 'high', 'low', 'close']] <= 0).sum().sum()),
            'off_grid_bars': int((~on).sum()), 'missing_grid_bars': int(len(after) - on.sum()),
            'max_abs_1h_logret': float(np.nanmax(np.abs(np.diff(np.log(df['close'].values)))))}


def align_universe(symbols: Sequence[str], data_dir: str, ref: str = 'AAPL', n_bars: int = None,
                   max_late_days: int = 5, max_missing_frac: float = 0.002):
    """-> (frames on the ref grid, quality DataFrame, dropped {sym: reason})."""
    raw = {}
    dropped = {}
    for s in symbols:
        try:
            raw[s] = load_raw(s, data_dir)
        except FileNotFoundError as e:
            dropped[s] = str(e)
    g = raw[ref]['Date']
    grid = pd.DatetimeIndex(g.iloc[:n_bars] if n_bars else g)
    q = pd.DataFrame([quality_row(s, df, grid) for s, df in raw.items()]).set_index('symbol')
    frames = {}
    for s, df in raw.items():
        late = (pd.Timestamp(q.loc[s, 'first']) - grid[0]).days
        if late > max_late_days:
            dropped[s] = f'history starts {q.loc[s, "first"][:10]} (> {max_late_days} days after grid start)'
            continue
        if q.loc[s, 'missing_grid_bars'] > max_missing_frac * len(grid):
            dropped[s] = f'{q.loc[s, "missing_grid_bars"]} missing grid bars'
            continue
        d = df.drop_duplicates('Date').set_index('Date').reindex(grid)
        c = d['close'].ffill().bfill()            # bfill only touches the first bars if the symbol starts late
        miss = d['close'].isna()
        for k in ('open', 'high', 'low'):
            d[k] = d[k].where(~miss, c)
        d['close'] = c; d['volume'] = d['volume'].fillna(0.0)
        frames[s] = d.rename_axis('Date').reset_index()
    return frames, q, dropped


# ===================================================================================== per-symbol labels
def _train_rows(n: int, train_end: int, h: int, warm: int):
    return np.arange(warm, max(train_end - h, warm))


def regime_thresholds(y: Dict[str, np.ndarray], train_end: int, h: int, mode: str = 'symbol',
                      warm: int = 300) -> Dict[str, Tuple[float, float]]:
    """Tercile thresholds of the target log-RV ``y[s]`` (per bar) from train rows only (purged by h).
    mode='symbol': each symbol's own terciles; 'global': terciles of the pooled train rows of all symbols."""
    tr = {s: v[_train_rows(len(v), train_end, h, warm)] for s, v in y.items()}
    if mode == 'global':
        a = np.concatenate(list(tr.values())); q = tuple(np.nanquantile(a, [1 / 3, 2 / 3]))
        return {s: q for s in y}
    return {s: tuple(np.nanquantile(v, [1 / 3, 2 / 3])) for s, v in tr.items()}


def regime_labels(y: np.ndarray, thr: Tuple[float, float]) -> np.ndarray:
    out = np.digitize(y, thr).astype(float); out[~np.isfinite(y)] = np.nan
    return out


def barrier_sigma(closes: Dict[str, np.ndarray], train_end: int, mode: str = 'symbol',
                  warm: int = 300) -> Dict[str, float]:
    """Per-bar log-return std from the train split [warm, train_end) only. 'symbol' = own sigma; 'global' = pooled."""
    r = {s: np.diff(np.log(np.asarray(c, float)))[warm:train_end - 1] for s, c in closes.items()}
    if mode == 'global':
        g = float(np.nanstd(np.concatenate(list(r.values()))))
        return {s: g for s in closes}
    return {s: float(np.nanstd(v)) for s, v in r.items()}


def barrier_labels(close: np.ndarray, h: int, k: float, sigma: float):
    """Vol-scaled symmetric triple barrier: pt = sl = k * sigma * sqrt(h) (labels.triple_barrier_labels, NaN where
    the outcome is unknown). Returns (labels in {-1, 0, 1}, hit = label != 0)."""
    b = k * sigma * np.sqrt(h)
    lab, _ = _labels_module().triple_barrier_labels(close, b, b, h, mark_incomplete=True)
    hit = np.where(np.isfinite(lab), (lab != 0).astype(float), np.nan)
    return lab, hit
