"""Volatility-forecast risk layer: ``VolForecaster`` (log realized-vol forecast) + ``RiskOverlay`` (forecast ->
target exposure) + a causal backtester and CLI. No orders are ever sent; this only computes exposures.

Timing convention (fixed for every backtest here): the exposure for period k+1 is decided from information at the
*close* of period k (the day's last 1h bar in the default daily mode) and executed at the *open* of period k+1.
The overnight gap close_k -> open_{k+1} is therefore earned with the old exposure, the period's open -> close move
with the new one, and costs are charged on |new - old| at the open.

    python -m model.risk backtest --folds 3                  # walk-forward comparison -> runs/risk/
    python -m model.risk fit --out checkpoints/risk          # fit on all history (deployment model)
    python -m model.risk predict --model checkpoints/risk    # today's forecast + recommended exposure per symbol

Forecasters (same overlay rules for all, so a gain can be attributed to the forecast):
  ewma : log-vol of an EWMA (half-life 35 bars) of squared 1h returns, scaled by sqrt(h)
  har  : HAR-RV (log RV over 7/35/147 bars) + time-of-day dummies, linear regression on train
  harx : log-HAR + the same exogenous columns as hgb (OLS); harx_lvl: HAR-X on variance levels
  hgb  : HistGradientBoosting on base + exogenous features (data/exog.py), one model per horizon, pooled symbols
  ens  : mean of the hgb and harx log-RV forecasts

Opt-in additions (defaults above unchanged): harnet / harnet_x (model/harnet.py: OLS-initialised HAR(-X) + residual
net, MSE loss by default (QLIKE optional), early stopping on val), ens2 (mean of configurable members, default harnet_x + harx), per-symbol
target / feature normalisation (``target_norm`` / ``feat_norm``) and cross-sectional commonality features
(``commonality=True``) for pooled multi-symbol training (see model/pooled.py).
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.append(ROOT)

SYMS = ['AAPL', 'GOOGL', 'QQQ', 'TQQQ']
HORIZONS = (7, 30)          # bars; 7 = one trading day
BARS_PER_DAY = 7
ANN = 252
WARM = 300                  # bars dropped at the start (rolling windows up to 147 bars + exog warm-up)
EPS = 1e-8
FORMAT_VERSION = 1
DEFAULT_DATA_DIR = os.path.join(ROOT, 'data', 'alpaca')
HGB_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                  l2_regularization=1.0, random_state=0)


# =========================================================================================== features
def roll_sum(x, w):
    c = np.cumsum(np.r_[0.0, x]); o = np.full(len(x), np.nan); o[w - 1:] = c[w:] - c[:-w]; return o


def ewm_var(r2, hl):
    return pd.Series(r2).ewm(halflife=hl, adjust=False).mean().values


def load_bars(sym: str, data_dir: str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    f = sorted(glob.glob(os.path.join(data_dir, f'{sym}_1h_alpaca_*.csv')))
    if not f:
        raise FileNotFoundError(f'{sym}: no {sym}_1h_alpaca_*.csv in {data_dir}')
    df = pd.read_csv(f[-1], usecols=['Date', 'open', 'high', 'low', 'close', 'volume'])
    df['Date'] = pd.to_datetime(df['Date'])
    return df


def day_index(dates) -> np.ndarray:
    """NY trading date per bar (``Date`` = naive UTC bar start)."""
    ny = pd.to_datetime(pd.Series(dates)).dt.tz_localize('UTC').dt.tz_convert('America/New_York')
    return ny.dt.date.values


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Causal price/volume features (identical to scripts/vol_exp.py). Row t uses bars <= t only."""
    c = df['close'].values.astype(float); lc = np.log(c)
    r = np.r_[0.0, np.diff(lc)]
    ny = pd.to_datetime(df['Date']).dt.tz_localize('UTC').dt.tz_convert('America/New_York')
    day = ny.dt.date.values
    first = np.r_[True, day[1:] != day[:-1]]
    tod = pd.Series(np.ones(len(df))).groupby(pd.Series(day)).cumsum().values - 1
    last = np.r_[day[1:] != day[:-1], True]
    F = {'r': r, 'absr': np.log(np.abs(r) + 1e-5), 'first': first.astype(float), 'tod': tod, 'last': last.astype(float),
         'dow': ny.dt.day_of_week.values.astype(float)}
    for k in (1, 7, 14, 30, 35, 147):
        F[f'lrv{k}'] = 0.5 * np.log(roll_sum(r ** 2, k) + EPS)
    pk = np.log(df['high'].values / df['low'].values) ** 2 / (4 * np.log(2))
    for k in (7, 35):
        F[f'park{k}'] = 0.5 * np.log(roll_sum(pk, k) / k + EPS)
    for hl in (7, 35, 147):
        F[f'ewm{hl}'] = 0.5 * np.log(ewm_var(r ** 2, hl) + EPS)
    F['cr7'] = roll_sum(r, 7); F['cr35'] = roll_sum(r, 35); F['cr147'] = roll_sum(r, 147)
    lv = np.log(df['volume'].values + 1.0)
    F['lvol_rel'] = lv - pd.Series(lv).rolling(147).mean().values
    F['gap'] = np.where(first, r, 0.0)
    F['tod_absr5'] = pd.Series(np.abs(r)).groupby(tod).transform(lambda s: s.rolling(5).mean()).values
    F['tod_absr5'] = np.log(F['tod_absr5'] + 1e-5)
    return pd.DataFrame(F)


def future_logvol(close: np.ndarray, h: int):
    """y_t = log sqrt(sum_{i=1..h} r_{t+i}^2) and the variance itself; NaN where the window runs past the end."""
    r = np.r_[0.0, np.diff(np.log(np.asarray(close, float)))]
    c2 = np.cumsum(np.r_[0.0, r ** 2]); n = len(r)
    rv2 = np.full(n, np.nan); t = np.arange(max(n - h, 0))
    rv2[t] = c2[t + 1 + h] - c2[t + 1]
    return 0.5 * np.log(rv2 + EPS), rv2


def _day_layout(dates):
    """(day ordinal per bar, index of each day's first bar, index of each day's last bar) on NY trading dates."""
    day = day_index(dates)
    new = np.r_[True, day[1:] != day[:-1]]
    k = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    last = np.r_[first[1:] - 1, len(day) - 1]
    return k, first, last


def future_logvol_days(dates, close: np.ndarray, d: int):
    """Daily-horizon target: y_t = log sqrt(sum of squared 1h log returns over the next ``d`` NY trading days after
    the day of bar t) -- the overnight gap is inside the first bar's return, so this is the daily realized variance
    built from hourly bars. Meant for decision bars (each day's last bar); NaN where the window runs past the end."""
    r = np.r_[0.0, np.diff(np.log(np.asarray(close, float)))]
    c2 = np.cumsum(np.r_[0.0, r ** 2])
    k, _, last = _day_layout(dates)
    rv2 = np.full(len(r), np.nan)
    ok = k + d < len(last)
    rv2[ok] = c2[last[k[ok] + d] + 1] - c2[last[k[ok]] + 1]
    return 0.5 * np.log(rv2 + EPS), rv2


DAILY_HAR_COLS = ('dlrv1', 'dlrv5', 'dlrv22')


def daily_har_features(df: pd.DataFrame) -> pd.DataFrame:
    """Classic daily HAR regressors from 1h bars (causal; row t uses bars <= t): log sqrt of today's realized
    variance so far (``dlrv1``; complete at the day's last bar) and of the mean daily RV over the last 5 / 22 days
    including today (``dlrv5`` / ``dlrv22``)."""
    r = np.r_[0.0, np.diff(np.log(df['close'].values.astype(float)))]
    c2 = np.cumsum(np.r_[0.0, r ** 2])
    k, first, last = _day_layout(df['Date'])
    t = np.arange(len(r))
    today = c2[t + 1] - c2[first[k]]
    full = c2[last + 1] - c2[first]                       # complete-day RV per day
    cf = np.cumsum(np.r_[0.0, full])
    out = {'dlrv1': 0.5 * np.log(today + EPS)}
    for w in (5, 22):
        lo = np.maximum(k - (w - 1), 0)
        prev = cf[k] - cf[lo]                             # complete days lo..k-1
        n = (k - lo + 1).astype(float)
        out[f'dlrv{w}'] = np.where(k >= w - 1, 0.5 * np.log((prev + today) / n + EPS), np.nan)
    return pd.DataFrame(out)


def feature_frame(df: pd.DataFrame, sym: str, symbols: Sequence[str], use_exog: bool = True,
                  earnings: str = 'proxy') -> pd.DataFrame:
    """Base + (optional) exog features + symbol dummies. ``earnings``: see data.exog.build_exog ('proxy' default)."""
    F = base_features(df)
    if use_exog:
        from data.exog import build_exog
        kw = {} if earnings == 'proxy' else {'earnings': earnings}
        F = pd.concat([F, build_exog(df['Date'], sym, df['close'].values, **kw)], axis=1)
    for s in symbols:
        F[f'sym_{s}'] = float(s == sym)
    return F


# ========================================================================================= forecaster
_BASE_COLS: List[str] = []


def _base_cols() -> List[str]:
    if not _BASE_COLS:
        d = pd.DataFrame({'Date': pd.date_range('2021-01-04 14:00', periods=200, freq='h'), 'open': 1.0, 'high': 1.0,
                          'low': 1.0, 'close': 1.0, 'volume': 1.0})
        _BASE_COLS.extend(base_features(d).columns)
    return _BASE_COLS


def _har_design(F: pd.DataFrame) -> np.ndarray:
    tod = np.eye(8)[F['tod'].values.astype(int).clip(0, 7)]
    sym = F[[c for c in F.columns if c.startswith('sym_')]].values
    return np.nan_to_num(np.column_stack([F['lrv7'], F['lrv35'], F['lrv147'], sym, tod, F['first'], F['last']]))


METHODS = ('ewma', 'har', 'harx', 'harx_lvl', 'hgb', 'ens')          # original set (CLI default)
NEW_METHODS = ('harnet', 'harnet_x', 'ens2', 'har_d')                 # opt-in additions (har_d: target_unit='day')
ALL_METHODS = METHODS + NEW_METHODS
EXOG_METHODS = ('harx', 'harx_lvl', 'hgb', 'ens', 'harnet_x', 'ens2')
ENS2_MEMBERS = ('harnet_x', 'harx')
NORM_SKIP_PREFIX = ('sym_', 'fomc_', 'cpi_', 'earn_')
NORM_SKIP = ('tod', 'first', 'last', 'dow')
COMMON_COLS = ('cs_lrv1', 'cs_lrv7', 'cs_lrv35', 'cs_lrv147', 'cs_disp7', 'mkt_lrv1', 'mkt_lrv7', 'mkt_lrv35',
               'mkt_lrv147')


def _harnet_module():
    """model/harnet.py loaded by file path (``model`` is also the name of model/model.py on some sys.paths)."""
    import importlib.util
    name = '_risk_harnet'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                         'harnet.py'))
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return sys.modules[name]


def commonality_features(frames: Dict[str, pd.DataFrame], feats: Dict[str, pd.DataFrame], market: str = 'SPY',
                         data_dirs=None) -> pd.DataFrame:
    """Market-wide intraday features on the shared bar grid (row t uses bar-t closes of every symbol only):
    cross-sectional mean of log RV over 1/7/35/147 bars across ``frames`` (NaN-aware, so late-listed symbols simply
    do not contribute), cross-sectional std of lrv7, and log RV of the market ETF (``market``, from ``frames`` or
    the cached 1h files, forward-filled on the grid like data/exog.py)."""
    import warnings
    syms = list(frames)
    n = len(frames[syms[0]])
    d0 = frames[syms[0]]['Date'].values
    if any(len(frames[s]) != n or not (frames[s]['Date'].values == d0).all() for s in syms):
        raise ValueError('commonality features need all symbols on one bar grid (see model/pooled.align_universe)')
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for k in (1, 7, 35, 147):
            M = np.vstack([feats[s][f'lrv{k}'].values for s in syms])
            out[f'cs_lrv{k}'] = np.nanmean(M, 0)
            if k == 7:
                out['cs_disp7'] = np.nanstd(M, 0)
    if market in frames:
        c = frames[market]['close'].values.astype(float)
    else:
        from data.exog import _load_close
        dirs = data_dirs or [DEFAULT_DATA_DIR, os.path.join(ROOT, 'data', 'exog', 'alpaca')]
        c = _load_close(market, pd.DatetimeIndex(pd.to_datetime(frames[syms[0]]['Date'])), dirs).values
    r = np.nan_to_num(np.r_[0.0, np.diff(np.log(c))])
    for k in (1, 7, 35, 147):
        out[f'mkt_lrv{k}'] = 0.5 * np.log(roll_sum(r ** 2, k) + EPS)
    return pd.DataFrame(out)


class VolForecaster:
    """Forecast future log realized vol ``log sqrt(sum r^2)`` over ``horizons`` (1h bars).

    methods: ewma | har (log-HAR + time of day) | harx (log-HAR + the same exogenous columns HGB uses, OLS) |
    harx_lvl (HAR-X in variance levels, prediction floored then logged) | hgb | ens (equal-weight mean of the
    hgb and harx log-RV forecasts).

    ``fit`` uses only samples whose target window ends before ``train_end`` (purged). Train-only statistics kept
    per symbol and horizon (on decision bars = each day's last bar): median / terciles of the train forecasts (the
    overlay's reference level and regime thresholds) and a variance calibration scale (for annualized vol output);
    plus the train means used to fill missing exogenous values for the linear models.
    """

    def __init__(self, method: str = 'hgb', horizons: Sequence[int] = HORIZONS, use_exog: bool = True,
                 symbols: Sequence[str] = SYMS, hgb_params: Optional[dict] = None, ewma_halflife: int = 35,
                 harnet_params: Optional[dict] = None, ens_members: Optional[Sequence[str]] = None,
                 target_norm: str = 'none', feat_norm: str = 'global', commonality: bool = False,
                 target_unit: str = 'bar'):
        if method not in ALL_METHODS:
            raise ValueError(method)
        if target_unit not in ('bar', 'day') or (method == 'har_d' and target_unit != 'day'):
            raise ValueError(f'target_unit {target_unit!r} (har_d needs target_unit="day")')
        self.target_unit = target_unit
        if target_norm not in ('none', 'global', 'symbol') or feat_norm not in ('global', 'symbol'):
            raise ValueError((target_norm, feat_norm))
        if target_norm != 'none' and method in ('harx_lvl', 'ewma'):
            raise ValueError(f'target_norm is not supported for {method}')
        self.harnet_params = dict(harnet_params or {})
        self.ens_members = tuple(ens_members) if ens_members else (ENS2_MEMBERS if method == 'ens2' else ())
        if any(m not in ('har', 'harx', 'hgb', 'harnet', 'harnet_x', 'har_d') for m in self.ens_members):
            raise ValueError(f'ens members {self.ens_members}')
        self.target_norm, self.feat_norm, self.commonality = target_norm, feat_norm, bool(commonality)
        self.tnorm: Dict[int, Dict[str, tuple]] = {}
        self.fscale: Dict[str, dict] = {}
        self.method, self.horizons, self.symbols = method, tuple(int(h) for h in horizons), list(symbols)
        self.use_exog = bool(use_exog) and method in EXOG_METHODS
        self.hgb_params = dict(HGB_PARAMS, **(hgb_params or {}))
        self.ewma_halflife = int(ewma_halflife)
        self.models: Dict[int, dict] = {}
        self.feature_cols: List[str] = []
        self.exog_cols: List[str] = []
        self.fill: Dict[str, float] = {}
        self.stats: Dict[str, Dict[int, dict]] = {}
        self.train_info: dict = {}

    # ---------------------------------------------------------------- features / design
    def _frame(self, df: pd.DataFrame, sym: str) -> pd.DataFrame:
        F = feature_frame(df, sym, self.symbols, self.use_exog)
        return self.add_day_features(F, df)

    def add_day_features(self, F: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """target_unit='day': append the daily HAR regressors (``DAILY_HAR_COLS``) unless present."""
        if self.target_unit != 'day' or all(c in F.columns for c in DAILY_HAR_COLS):
            return F
        return pd.concat([F, daily_har_features(df)], axis=1)

    # target / training rows: 'bar' = h-bar-ahead log RV on every bar; 'day' = next-h-trading-days log RV on
    # decision bars (each day's last bar) only, purged by h * BARS_PER_DAY bars (>= the target window length)
    def _target(self, df: pd.DataFrame, h: int):
        if self.target_unit == 'day':
            return future_logvol_days(df['Date'], df['close'].values, h)
        return future_logvol(df['close'].values, h)

    def _purge(self, h: int) -> int:
        return h * BARS_PER_DAY if self.target_unit == 'day' else h

    def _rows(self, F: pd.DataFrame, lo: int, hi: int) -> np.ndarray:
        t = np.arange(lo, max(hi, lo))
        if self.target_unit == 'day':
            t = t[F['last'].values[t] > 0]
        return t

    def features(self, frames: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        out = {s: self._frame(frames[s], s) for s in frames}
        if self.commonality:
            C = commonality_features(frames, out)
            out = {s: pd.concat([F, C], axis=1) for s, F in out.items()}
        return out

    def _parts(self):
        if self.method == 'ens2':
            return list(self.ens_members)
        return {'ens': ['hgb', 'harx']}.get(self.method, [self.method])

    def _n_seq(self) -> int:
        hp = dict(_harnet_module().DEFAULTS, **self.harnet_params)
        return int(hp['n_seq']) if hp['arch'] == 'tcn' else 0

    def _design(self, part: str, F: pd.DataFrame) -> np.ndarray:
        if part == 'hgb':
            return F[self.feature_cols].values.astype(np.float32)
        if part == 'har_d':
            sym = F[[c for c in F.columns if c.startswith('sym_')]].values
            return np.nan_to_num(np.column_stack([F[list(DAILY_HAR_COLS)].values, sym]))
        H = _har_design(F)
        if part == 'har':
            return H
        if part == 'harnet':
            X = H
        else:
            X = F[self.exog_cols].astype(float).fillna(pd.Series(self.fill)).values
            if part == 'harx_lvl':  # HAR regressors as variances (levels)
                H = H.copy(); H[:, :3] = np.exp(2 * H[:, :3])
            X = np.column_stack([H, np.nan_to_num(X)])
        if part in ('harnet', 'harnet_x') and self._n_seq():   # last n_seq bars of log|r|, oldest first
            a = F['absr']
            X = np.column_stack([X] + [a.shift(i).values for i in range(self._n_seq() - 1, -1, -1)])
        return X

    def _n_lin(self, part: str, F: pd.DataFrame) -> int:
        return self._design(part, F.iloc[:2]).shape[1] - (self._n_seq() if part in ('harnet', 'harnet_x') else 0)

    # per-symbol feature scaler (feat_norm='symbol'); train rows only
    def _norm_cols(self, cols) -> List[str]:
        return [c for c in cols if c not in NORM_SKIP and not c.startswith(NORM_SKIP_PREFIX)]

    def _prep(self, sym: str, F: pd.DataFrame) -> pd.DataFrame:
        if self.feat_norm != 'symbol':
            return F
        sc = self.fscale[sym]; F = F.copy(); cols = list(sc['mu'])
        F[cols] = (F[cols].astype(float) - pd.Series(sc['mu'])) / pd.Series(sc['sd'])
        return F

    def _tn(self, h: int, sym: str, n: int):
        """(off, scl) arrays of the target normalisation for ``n`` rows of ``sym`` (None when target_norm='none')."""
        if self.target_norm == 'none':
            return None, None
        mu, sd = self.tnorm[h][sym]
        return np.full(n, mu), np.full(n, sd)

    # ---------------------------------------------------------------- fit / predict
    def fit(self, frames: Dict[str, pd.DataFrame], train_end: int, feats=None,
            val_end: Optional[int] = None) -> 'VolForecaster':
        """Fit on bars [WARM, train_end - h) of every symbol (bar index on each symbol's own frame).
        ``val_end`` is only used by the harnet parts (early stopping on [train_end, val_end - h)); without it they
        hold out the last 15% of each symbol's training bars (purged by h)."""
        feats = feats if feats is not None else self.features(frames)
        if self.target_unit == 'day':
            feats = {s: (self.add_day_features(F, frames[s]) if s in frames else F) for s, F in feats.items()}
        syms = [s for s in self.symbols if s in frames]
        cols = list(feats[syms[0]].columns)
        if self.feat_norm == 'symbol':
            nc = self._norm_cols(cols)
            self.fscale = {}
            for s in syms:
                tr = feats[s][nc].iloc[WARM:train_end].astype(float)
                mu, sd = tr.mean(), tr.std()
                sd = sd.where(sd > 1e-12, 1.0).fillna(1.0); mu = mu.fillna(0.0)
                self.fscale[s] = {'mu': {c: float(v) for c, v in mu.items()}, 'sd': {c: float(v) for c, v in sd.items()}}
            feats = {s: self._prep(s, feats[s]) if s in self.fscale else feats[s] for s in feats}
        self.feature_cols = cols if 'hgb' in self._parts() else []
        self.exog_cols = [c for c in cols if c not in _base_cols() and not c.startswith('sym_')] if self.use_exog else []
        if self.commonality and not self.use_exog:   # commonality columns enter the linear models without exog too
            self.exog_cols = [c for c in COMMON_COLS if c in cols]
        if self.exog_cols:
            tr = pd.concat([feats[s][self.exog_cols].iloc[WARM:train_end] for s in syms]).astype(float)
            self.fill = {c: (float(v) if np.isfinite(v) else 0.0) for c, v in tr.mean().items()}
        self.models = {}
        self.tnorm = {}
        for h in self.horizons:
            if self.method == 'ewma':
                continue
            self.models[h] = {}
            if self.target_norm != 'none':
                ys = {s: self._target(frames[s], h)[0][self._rows(feats[s], WARM, train_end - self._purge(h))]
                      for s in syms}
                allv = np.concatenate(list(ys.values()))
                g = (float(np.nanmean(allv)), float(np.nanstd(allv)))
                self.tnorm[h] = {s: ((float(np.nanmean(ys[s])), float(np.nanstd(ys[s]) + 1e-12))
                                     if self.target_norm == 'symbol' else g) for s in syms}
            for part in self._parts():
                if part in ('harnet', 'harnet_x'):
                    self.models[h][part] = self._fit_harnet(part, h, frames, feats, syms, train_end, val_end)
                    continue
                X, Y = [], []
                for s in syms:
                    y, rv2 = self._target(frames[s], h)
                    t = self._rows(feats[s], WARM, train_end - self._purge(h))
                    X.append(self._design(part, feats[s].iloc[t])); yt = rv2[t] if part == 'harx_lvl' else y[t]
                    if self.target_norm != 'none':
                        mu, sd = self.tnorm[h][s]; yt = (yt - mu) / sd
                    Y.append(yt)
                X = np.concatenate(X); Y = np.concatenate(Y); m = np.isfinite(Y)
                if part == 'hgb':
                    from sklearn.ensemble import HistGradientBoostingRegressor
                    mdl = HistGradientBoostingRegressor(**self.hgb_params).fit(X[m], Y[m])
                else:
                    from sklearn.linear_model import LinearRegression
                    mdl = LinearRegression().fit(X[m], Y[m])
                    if part == 'harx_lvl':
                        mdl.floor_ = float(np.quantile(Y[m], 0.01))
                self.models[h][part] = mdl
        # train-only statistics on decision bars
        self.stats = {}
        for s in syms:
            P = self._predict_prepped(s, frames[s], feats[s])
            last = feats[s]['last'].values > 0
            self.stats[s] = {}
            for j, h in enumerate(self.horizons):
                t = np.arange(WARM, max(train_end - self._purge(h), WARM))
                y, rv2 = self._target(frames[s], h)
                p = P[t, j]; dm = last[t] & np.isfinite(p)
                cm = np.isfinite(rv2[t]) & np.isfinite(p)
                if self.target_unit == 'day':
                    cm &= last[t]
                self.stats[s][h] = {
                    'median': float(np.median(p[dm])),
                    'q33': float(np.quantile(p[dm], 1 / 3)), 'q67': float(np.quantile(p[dm], 2 / 3)),
                    'var_scale': float(np.mean(rv2[t][cm] / np.exp(2 * p[cm]))),
                }
        d0 = frames[syms[0]]['Date']
        self.train_info = {'train_end': int(train_end), 'train_end_date': str(d0.iloc[min(train_end, len(d0)) - 1]),
                           'symbols': syms}
        return self

    def _fit_harnet(self, part, h, frames, feats, syms, train_end, val_end):
        HN = _harnet_module().HARNet
        rows = {'tr': ([], [], [], [], []), 'va': ([], [], [], [], [])}
        for s in syms:
            y, rv2 = self._target(frames[s], h)
            ph = self._purge(h)
            hi = max(train_end - ph, WARM)
            if val_end is not None:
                spans = {'tr': self._rows(feats[s], WARM, hi), 'va': self._rows(feats[s], train_end, val_end - ph)}
            else:
                cut = WARM + int((hi - WARM) * 0.85)
                spans = {'tr': self._rows(feats[s], WARM, cut - ph), 'va': self._rows(feats[s], cut, hi)}
            for k, t in spans.items():
                X = self._design(part, feats[s].iloc[t]); off, scl = self._tn(h, s, len(t))
                rows[k][0].append(X); rows[k][1].append(y[t]); rows[k][2].append(rv2[t])
                rows[k][3].append(np.zeros(len(t)) if off is None else off)
                rows[k][4].append(np.ones(len(t)) if scl is None else scl)
        tr = [np.concatenate(v) for v in rows['tr']]; va = [np.concatenate(v) for v in rows['va']]
        n_lin = self._n_lin(part, feats[syms[0]])
        return HN(n_lin, **self.harnet_params).fit(tr[0], tr[1], tr[2], va[0], va[1], va[2], tr[3], tr[4], va[3], va[4])

    def predict_one(self, sym: str, df: pd.DataFrame, F: Optional[pd.DataFrame] = None) -> np.ndarray:
        """(n_bars, n_horizons) predicted log RV for every bar of ``df`` (row t = forecast made at close of t)."""
        if self.method != 'ewma':
            if F is None:
                if self.commonality:
                    raise ValueError('commonality forecasters need F = features(frames) over the whole universe')
                F = self._frame(df, sym)
            F = self._prep(sym, self.add_day_features(F, df))
        return self._predict_prepped(sym, df, F)

    def _predict_prepped(self, sym: str, df: pd.DataFrame, F: Optional[pd.DataFrame] = None) -> np.ndarray:
        out = np.full((len(df), len(self.horizons)), np.nan)
        if self.method == 'ewma':
            r = np.r_[0.0, np.diff(np.log(df['close'].values.astype(float)))]
            lv = 0.5 * np.log(ewm_var(r ** 2, self.ewma_halflife) + EPS)
            for j, h in enumerate(self.horizons):
                out[:, j] = lv + 0.5 * np.log(h * (BARS_PER_DAY if self.target_unit == 'day' else 1))
        else:
            if F is None:
                F = self._frame(df, sym)
            F = self.add_day_features(F, df)
            Xs = {part: self._design(part, F) for part in self._parts()}
            for j, h in enumerate(self.horizons):
                ps = []
                off, scl = self._tn(h, sym, len(df))
                for part, X in Xs.items():
                    mdl = self.models[h][part]
                    if part in ('harnet', 'harnet_x'):
                        ps.append(mdl.predict(X, off, scl)); continue
                    p = mdl.predict(X)
                    if part == 'harx_lvl':
                        p = 0.5 * np.log(np.maximum(p, mdl.floor_) + EPS)
                    if off is not None:
                        p = off + scl * p
                    ps.append(p)
                out[:, j] = np.mean(ps, 0)
        out[:WARM] = np.nan
        return out

    def predict(self, frames, feats=None) -> Dict[str, np.ndarray]:
        feats = feats if feats is not None else self.features(frames)
        return {s: self.predict_one(s, frames[s], feats[s]) for s in frames}

    def annual_vol(self, sym: str, logvol: np.ndarray, h: int) -> np.ndarray:
        """Calibrated annualized vol forecast: sqrt(var_scale * exp(2p) * bars_per_year / h)."""
        st = self.stats[sym][h]
        bars = h * BARS_PER_DAY if self.target_unit == 'day' else h
        return np.sqrt(st['var_scale'] * np.exp(2 * np.asarray(logvol)) * ANN * BARS_PER_DAY / bars)

    # ---------------------------------------------------------------- persistence
    def config(self) -> dict:
        c = {'method': self.method, 'horizons': list(self.horizons), 'use_exog': self.use_exog,
             'symbols': self.symbols, 'hgb_params': self.hgb_params, 'ewma_halflife': self.ewma_halflife}
        # opt-in options are written only when used, so existing configs / checkpoints stay identical
        for k, default in (('harnet_params', {}), ('ens_members', ()), ('target_norm', 'none'),
                           ('feat_norm', 'global'), ('commonality', False), ('target_unit', 'bar')):
            v = getattr(self, k)
            if (tuple(v) if isinstance(v, (list, tuple)) else v) != default:
                c[k] = list(v) if isinstance(v, tuple) else v
        return c

    def save(self, path: str) -> None:
        import sklearn
        os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
        blob = {'format_version': FORMAT_VERSION, 'config': self.config(), 'feature_cols': self.feature_cols,
                'exog_cols': self.exog_cols, 'fill': self.fill,
                'stats': self.stats, 'train_info': self.train_info,
                'models': {h: {p: (m.to_state() if hasattr(m, 'to_state') else m) for p, m in d.items()}
                           for h, d in self.models.items()},
                'sklearn_version': sklearn.__version__}
        if self.tnorm:
            blob['tnorm'] = self.tnorm
        if self.fscale:
            blob['fscale'] = self.fscale
        with open(path, 'wb') as f:
            pickle.dump(blob, f)
        meta = {k: v for k, v in blob.items() if k not in ('models', 'fscale')}
        if 'tnorm' in meta:
            meta['tnorm'] = {str(h): v for h, v in meta['tnorm'].items()}
        meta['stats'] = {s: {str(h): v for h, v in d.items()} for s, d in self.stats.items()}
        with open(os.path.splitext(path)[0] + '.json', 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=1)

    @classmethod
    def load(cls, path: str) -> 'VolForecaster':
        with open(path, 'rb') as f:
            blob = pickle.load(f)
        if blob.get('format_version') != FORMAT_VERSION:
            raise ValueError(f'{path}: format {blob.get("format_version")} != {FORMAT_VERSION}')
        c = blob['config']
        self = cls(c['method'], c['horizons'], c['use_exog'], c['symbols'], c['hgb_params'], c['ewma_halflife'],
                   c.get('harnet_params'), c.get('ens_members'), c.get('target_norm', 'none'),
                   c.get('feat_norm', 'global'), c.get('commonality', False), c.get('target_unit', 'bar'))
        self.models = {}
        for h, d in blob['models'].items():
            self.models[int(h)] = {}
            for p, m in d.items():
                if isinstance(m, dict) and m.get('__harnet__'):
                    m = _harnet_module().HARNet.from_state(m)
                self.models[int(h)][p] = m
        self.tnorm = {int(h): v for h, v in blob.get('tnorm', {}).items()}
        self.fscale = blob.get('fscale', {})
        self.exog_cols, self.fill = blob['exog_cols'], blob['fill']
        self.feature_cols, self.stats, self.train_info = blob['feature_cols'], blob['stats'], blob['train_info']
        return self

    # ---------------------------------------------------------------- walk-forward
    @staticmethod
    def fold_bounds(n: int, fold: int, n_folds: int, ratios=(0.7, 0.15, 0.15)):
        """Expanding folds (same rule as train.walk_forward_length / scripts/vol_exp.py): (train_end, val_end, end)."""
        L = int(round(n * (1.0 - (n_folds - 1 - fold) * ratios[2] / sum(ratios))))
        a = int(L * ratios[0] / sum(ratios)); b = int(L * (ratios[0] + ratios[1]) / sum(ratios))
        return a, b, L

    @classmethod
    def walk_forward(cls, frames, n_folds: int = 3, folds: Optional[Iterable[int]] = None, feats=None, **kw):
        """Yield (fold, (train_end, val_end, end), fitted forecaster, predictions) -- refit per fold on train only.
        Bounds are snapped to day starts so that every split begins with a full trading day."""
        n = min(len(v) for v in frames.values())
        day = day_index(frames[next(iter(frames))]['Date'])
        first = np.r_[True, day[1:] != day[:-1]]
        starts = np.flatnonzero(first[:n])

        def snap(i):
            j = np.searchsorted(starts, i)
            return int(starts[j]) if j < len(starts) else n
        fc0 = cls(**kw)
        feats = feats if feats is not None else fc0.features(frames)
        for f in (folds if folds is not None else range(n_folds)):
            a, b, L = cls.fold_bounds(n, f, n_folds)
            a, b, L = snap(a), snap(b), (snap(L) if L < n else n)
            fc = cls(**kw).fit(frames, a, feats, val_end=b)
            yield f, (a, b, L), fc, fc.predict(frames, feats)


# ============================================================================================ overlay
@dataclass
class OverlayConfig:
    policy: str = 'vt'              # 'bh' | 'vt' (vol targeting) | 'regime' | 'combo' (vt x regime)
    horizon: int = 7
    target_k: float = 1.0           # target vol = target_k * (train-median forecast vol of the symbol)
    cap: float = 1.0                # max exposure (1.5 = leverage allowed)
    floor: float = 0.0              # min exposure
    band: float = 0.0               # no-trade band: keep the current exposure if |target - current| <= band
    smooth: float = 1.0             # EMA weight on the new raw target (1 = no smoothing)
    high_mult: float = 0.5          # regime: exposure multiplier when the forecast is in the train high tercile
    mid_mult: float = 1.0           # regime: multiplier in the middle tercile (low tercile = 1)
    dd_threshold: Optional[float] = None   # drawdown brake: active when strategy drawdown > threshold
    dd_mult: float = 0.5            # exposure multiplier while the brake is active
    dd_release: float = 0.5         # brake released when drawdown < threshold * dd_release

    def to_dict(self):
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in {f.name for f in dataclasses.fields(cls)}})


class RiskOverlay:
    """Maps a log-vol forecast to a target exposure per decision. ``stats`` = forecaster.stats[symbol] (train-only)."""

    def __init__(self, cfg: OverlayConfig, stats: Dict[int, dict]):
        self.cfg, self.st = cfg, stats[cfg.horizon] if cfg.policy != 'bh' else None
        self.reset()

    def reset(self, position: float = 0.0):
        self.position, self.ema, self.brake = float(position), None, False

    def raw_target(self, logvol) -> np.ndarray:
        """Stateless part: exposure before smoothing / drawdown brake / clipping / band. NaN where forecast is NaN."""
        p = np.asarray(logvol, float); c = self.cfg
        if c.policy == 'bh':
            return np.ones_like(p)
        vt = c.target_k * np.exp(self.st['median'] - p)
        reg = np.where(p > self.st['q67'], c.high_mult, np.where(p > self.st['q33'], c.mid_mult, 1.0))
        out = {'vt': vt, 'regime': reg, 'combo': vt * reg}[c.policy]
        return np.where(np.isfinite(p), out, np.nan)

    def regime(self, logvol) -> np.ndarray:
        p = np.asarray(logvol, float)
        return np.where(p > self.st['q67'], 2, np.where(p > self.st['q33'], 1, 0))

    def step(self, raw: float, drawdown: float = 0.0) -> float:
        """Decide the exposure for the next period from the raw target and the strategy drawdown at this close."""
        c = self.cfg
        if not np.isfinite(raw):
            return self.position
        self.ema = raw if self.ema is None else c.smooth * raw + (1 - c.smooth) * self.ema
        tgt = self.ema
        if c.dd_threshold is not None:
            if not self.brake and drawdown > c.dd_threshold:
                self.brake = True
            elif self.brake and drawdown < c.dd_threshold * c.dd_release:
                self.brake = False
            if self.brake:
                tgt *= c.dd_mult
        tgt = float(np.clip(tgt, c.floor, c.cap))
        outside = not (c.floor - 1e-12 <= self.position <= c.cap + 1e-12)
        if outside or abs(tgt - self.position) > c.band:
            self.position = tgt
        return self.position


# ============================================================================================ backtest
def periods(df: pd.DataFrame, mode: str = 'daily') -> pd.DataFrame:
    """Per decision period: gap (prev close -> open) and intra (open -> close) simple returns, the bar index of the
    period's last bar (= decision bar) and its first bar. ``daily``: one period per NY trading day; ``bar``: per bar."""
    o = df['open'].values.astype(float); c = df['close'].values.astype(float)
    if mode == 'bar':
        first = np.arange(len(df)); last = first
    else:
        day = day_index(df['Date'])
        first = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
        last = np.r_[first[1:] - 1, len(df) - 1]
    prev_c = np.r_[np.nan, c[last[:-1]]]
    return pd.DataFrame({'first': first, 'last': last, 'gap': o[first] / prev_c - 1, 'intra': c[last] / o[first] - 1,
                         'date': pd.to_datetime(df['Date'].values[last]).normalize()})


def simulate(gap, intra, raw, overlay: RiskOverlay, cost_bps: float = 5.0, k0: int = 1, k1: Optional[int] = None,
             next_decision: bool = False, cash_rate: float = 0.0, borrow_rate: float = 0.0,
             periods_per_year: float = ANN):
    """Run the overlay over periods [k0, k1). Exposure in period k is decided at the close of period k-1 from
    ``raw[k-1]`` and the strategy drawdown at that close; executed at the open of period k. Starts flat (0).

    ``cash_rate`` / ``borrow_rate`` (annual, simple, default 0 = old behaviour): each period the uninvested part
    ``max(1 - pos, 0)`` earns ``cash_rate / periods_per_year`` and the levered part ``max(pos - 1, 0)`` pays
    ``borrow_rate / periods_per_year`` (accrued on the period's exposure ``pos``).

    Returns dict with per-period net returns ``ret``, exposure ``pos`` (held during the open->close of each period)
    and ``trade`` = |pos_k - pos_{k-1}|."""
    k1 = len(gap) if k1 is None else k1
    assert k0 >= 1
    overlay.reset(0.0)
    c = cost_bps * 1e-4
    n = k1 - k0; ret = np.zeros(n); pos = np.zeros(n); trade = np.zeros(n)
    eq, peak, prev = 1.0, 1.0, 0.0
    for i, k in enumerate(range(k0, k1)):
        dd = 1.0 - eq / peak
        p = overlay.step(raw[k - 1], dd)
        g = 0.0 if not np.isfinite(gap[k]) else gap[k]
        r = (1 + prev * g) * (1 - c * abs(p - prev)) * (1 + p * intra[k]) - 1
        if cash_rate or borrow_rate:
            r += (max(1.0 - p, 0.0) * cash_rate - max(p - 1.0, 0.0) * borrow_rate) / periods_per_year
        ret[i], pos[i], trade[i] = r, p, abs(p - prev)
        eq *= 1 + r; peak = max(peak, eq); prev = p
    out = {'ret': ret, 'pos': pos, 'trade': trade, 'drawdown': 1.0 - eq / peak}
    if next_decision:  # exposure for the period after k1-1, decided at its close (mutates the overlay state)
        out['next_pos'] = overlay.step(raw[k1 - 1], out['drawdown'])
    return out


def metrics(ret, pos=None, trade=None, ann: int = ANN, rf: float = 0.0) -> dict:
    """Per-period return metrics. ``rf`` = annual risk-free rate: Sharpe / Sortino use ``ret - rf / ann``
    (default 0 = raw returns, the old behaviour); CAGR / MDD / Calmar always use the raw returns."""
    ret = np.asarray(ret, float); n = len(ret)
    ex = ret - rf / ann if rf else ret
    eq = np.cumprod(1 + ret); dd = 1 - eq / np.maximum.accumulate(np.r_[1.0, eq])[1:]
    yrs = n / ann
    cagr = float(eq[-1] ** (1 / yrs) - 1) if n else np.nan
    sd = float(np.std(ret, ddof=1)) if n > 1 else np.nan
    down = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    mdd = float(dd.max())
    out = {'cagr': cagr, 'vol': sd * np.sqrt(ann), 'sharpe': float(np.mean(ex) / (sd + 1e-12) * np.sqrt(ann)),
           'sortino': float(np.mean(ex) / (down + 1e-12) * np.sqrt(ann)), 'mdd': mdd,
           'calmar': cagr / mdd if mdd > 0 else np.nan, 'days': n}
    if pos is not None:
        out['expo'] = float(np.mean(pos))
    if trade is not None:
        out['turnover'] = float(np.sum(trade[1:]) / yrs)   # annual one-way, excluding the initial entry
    return out


def sharpe(ret, ann=ANN):
    ret = np.asarray(ret, float); return float(np.mean(ret) / (np.std(ret, ddof=1) + 1e-12) * np.sqrt(ann))


def stationary_bootstrap_idx(n, B, mean_block, rng):
    p = 1.0 / mean_block
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    new = rng.random((B, n)) < p; rnd = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], rnd[:, t], (idx[:, t - 1] + 1) % n)
    return idx


_BOOT_CACHE: dict = {}


def sharpe_diff_test(a, b, B: int = 4000, mean_block: int = 10, seed: int = 0, ann: int = ANN) -> dict:
    """Paired stationary bootstrap of Sharpe(a) - Sharpe(b) on aligned daily returns.
    p = two-sided bootstrap p-value of the difference being 0 (from the centred bootstrap distribution)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d0 = sharpe(a, ann) - sharpe(b, ann)
    key = (len(a), B, mean_block, seed)
    if key not in _BOOT_CACHE:
        _BOOT_CACHE.clear(); _BOOT_CACHE[key] = stationary_bootstrap_idx(len(a), B, mean_block, np.random.default_rng(seed))
    idx = _BOOT_CACHE[key]
    A, Bm = a[idx], b[idx]
    sa = A.mean(1) / (A.std(1, ddof=1) + 1e-12); sb = Bm.mean(1) / (Bm.std(1, ddof=1) + 1e-12)
    d = (sa - sb) * np.sqrt(ann)
    p = float(np.mean(np.abs(d - d0) >= abs(d0)))
    return {'dsharpe': float(d0), 'ci_lo': float(np.quantile(d, 0.025)), 'ci_hi': float(np.quantile(d, 0.975)),
            'p': p, 'n_days': int(len(a))}


# ========================================================================================= experiment
def policy_grid(family: str) -> List[OverlayConfig]:
    G = []
    if family in ('vt', 'vt15'):
        cap = 1.0 if family == 'vt' else 1.5
        for h in HORIZONS:
            for k in (0.6, 0.8, 1.0, 1.25, 1.5):
                for band in (0.0, 0.1, 0.2):
                    for sm in (1.0, 0.5):
                        for fl in (0.0, 0.25):
                            G.append(OverlayConfig('vt', h, k, cap, fl, band, sm))
    elif family == 'regime':
        for h in HORIZONS:
            for hi in (0.0, 0.25, 0.5):
                for mid in (1.0, 0.75):
                    G.append(OverlayConfig('regime', h, high_mult=hi, mid_mult=mid))
    elif family == 'combo':
        for h in HORIZONS:
            for k in (0.8, 1.0, 1.25):
                for hi in (0.5, 1.0):
                    for dd in (None, 0.1, 0.2, 0.3):
                        G.append(OverlayConfig('combo', h, k, 1.0, 0.0, 0.1, 1.0, hi, 1.0, dd))
    elif family == 'vt_fixed':      # a pre-set default (no val selection) to check robustness of the selection
        G.append(OverlayConfig('vt', 7, 1.0, 1.0, 0.0, 0.1, 1.0))
    elif family == 'vt_default':    # opt-in: the recommended deployment default (= DEFAULT_POLICY below)
        G.append(OverlayConfig('vt', 30, 0.6, 1.0, 0.0, 0.2, 0.5))
    elif family == 'bh':
        G.append(OverlayConfig('bh'))
    return G


FAMILIES = ['vt', 'vt15', 'regime', 'combo', 'vt_fixed']


def to_daily(res: dict, dates) -> dict:
    """Aggregate a bar-mode ``simulate`` result to NY trading days: compounded ``ret``, mean ``pos``, summed
    ``trade`` (so daily metrics / bootstrap tests stay comparable with the daily mode)."""
    d = pd.to_datetime(np.asarray(dates)).normalize()
    key = np.r_[True, d[1:] != d[:-1]].cumsum() - 1
    n = int(key[-1]) + 1 if len(key) else 0
    lr = np.bincount(key, np.log1p(res['ret']), n)
    cnt = np.bincount(key, None, n)
    out = {'ret': np.expm1(lr), 'pos': np.bincount(key, res['pos'], n) / cnt,
           'trade': np.bincount(key, res['trade'], n), 'drawdown': res['drawdown']}
    return out


def _run(per, preds, stats, cfg, sym, window, cost, carry=None):
    """``carry`` (optional): dict(cash_rate, borrow_rate, periods_per_year, bar_mode) -> simulate kwargs; bar-mode
    results are aggregated to daily returns."""
    P = per[sym]; k0, k1 = window
    kw = {} if not carry else {k: carry[k] for k in ('cash_rate', 'borrow_rate', 'periods_per_year')}
    if cfg.policy == 'bh':
        out = simulate(P['gap'].values, P['intra'].values, np.ones(len(P)), RiskOverlay(cfg, {}), cost, k0, k1, **kw)
    else:
        ov = RiskOverlay(cfg, stats[sym])
        raw = ov.raw_target(preds[sym][P['last'].values, HORIZONS.index(cfg.horizon)])
        out = simulate(P['gap'].values, P['intra'].values, raw, ov, cost, k0, k1, **kw)
    if carry and carry.get('bar_mode'):
        out = to_daily(out, P['date'].values[k0:k1])
    return out


SELECT_OBJECTIVES = ('sharpe', 'calmar', 'mdd', 'sortino')


def select_score(ret, objective: str = 'sharpe', rf: float = 0.0) -> float:
    """Validation score of one daily return series (higher = better). ``mdd`` = -max drawdown (pure risk
    minimisation; tends to pick the lowest exposure), ``calmar`` = CAGR / MDD."""
    if objective == 'sharpe':
        return sharpe(np.asarray(ret, float) - rf / ANN) if rf else sharpe(ret)
    m = metrics(ret, rf=rf)
    if objective == 'mdd':
        return -m['mdd']
    if objective == 'calmar':
        return m['calmar'] if np.isfinite(m['calmar']) else -np.inf
    if objective == 'sortino':
        return m['sortino']
    raise ValueError(f'objective must be one of {SELECT_OBJECTIVES}')


def forecast_accuracy(fc, pr, frames, lo, hi) -> dict:
    """Test-period forecast errors pooled over symbols: log-RV MSE (all bars / decision bars) and QLIKE with the
    train-only variance scale."""
    out = {}
    for j, h in enumerate(fc.horizons):
        e, ed, ql = [], [], []
        for s, df in frames.items():
            y, rv2 = future_logvol(df['close'].values, h)
            t = np.arange(lo, hi - h); p = pr[s][t, j]
            last = np.r_[day_index(df['Date'])[1:] != day_index(df['Date'])[:-1], True][t]
            e.append((y[t] - p) ** 2); ed.append(((y[t] - p) ** 2)[last])
            f2 = fc.stats[s][h]['var_scale'] * np.exp(2 * p); r2 = rv2[t] + EPS
            ql.append(r2 / f2 - np.log(r2 / f2) - 1)
        out[h] = {'mse': float(np.mean(np.concatenate(e))), 'mse_dec': float(np.mean(np.concatenate(ed))),
                  'qlike': float(np.mean(np.concatenate(ql)))}
    return out


TEST_PAIRS = (('hgb', 'ewma'), ('hgb', 'har'), ('hgb', 'harx'), ('ens', 'ewma'), ('ens', 'har'), ('ens', 'harx'),
              ('harx', 'ewma'), ('har', 'ewma'), ('hgb', 'bh'), ('ens', 'bh'), ('ewma', 'bh'))


def backtest_main(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    frames = {s: load_bars(s, a.data_dir) for s in a.symbols}
    n = min(len(v) for v in frames.values())
    frames = {s: v.iloc[:n].reset_index(drop=True) for s, v in frames.items()}
    d0 = frames[a.symbols[0]]['Date']
    assert all((v['Date'].values == d0.values).all() for v in frames.values()), 'symbols must share one bar grid'
    rebalance = getattr(a, 'rebalance', 'daily')
    per = {s: periods(frames[s], 'bar' if rebalance == 'bar' else 'daily') for s in a.symbols}
    objective = getattr(a, 'select', 'sharpe')
    rf = float(getattr(a, 'cash_rate', 0.0) or 0.0)
    carry = None
    if rebalance == 'bar' or rf or getattr(a, 'borrow_rate', 0.0):
        carry = {'cash_rate': rf, 'borrow_rate': float(getattr(a, 'borrow_rate', 0.0) or 0.0),
                 'periods_per_year': ANN * (BARS_PER_DAY if rebalance == 'bar' else 1), 'bar_mode': rebalance == 'bar'}
    families = list(getattr(a, 'families', None) or FAMILIES)
    print(f'bars={n} periods={len(per[a.symbols[0]])} symbols={a.symbols} rebalance={rebalance} select={objective} '
          f'cash={rf} borrow={carry["borrow_rate"] if carry else 0.0}', flush=True)
    feats_x = VolForecaster('hgb', symbols=a.symbols).features(frames)
    feats_b = VolForecaster('har', symbols=a.symbols).features(frames)
    print(f'features ready ({time.time() - t0:.0f}s), exog n_feat={feats_x[a.symbols[0]].shape[1]}', flush=True)
    records, daily, frecs, chosen, allscores = [], {}, [], [], {}
    last0 = per[a.symbols[0]]['last'].values
    dates = per[a.symbols[0]]['date']
    for fold in range(a.folds):
        fcs = {}
        for meth in a.forecasters:
            F = feats_x if meth in EXOG_METHODS else feats_b
            (_, (tr, va, L), fc, pr), = VolForecaster.walk_forward(frames, a.folds, [fold], F, method=meth,
                                                                     symbols=a.symbols)
            fcs[meth] = (fc, pr)
            acc = forecast_accuracy(fc, pr, frames, va, L)
            for h, m in acc.items():
                frecs.append({'fold': fold, 'forecaster': meth, 'h': h, **m})
        # period windows: val = days whose last bar lies in [tr, va), test = [va, L)
        k_tr = int(np.searchsorted(last0, tr)); k_va = int(np.searchsorted(last0, va)); k_L = int(np.searchsorted(last0, L))
        W = {'val': (k_tr, k_va), 'test': (k_va, k_L)}
        print(f'[fold {fold}] train<{d0.iloc[tr].date()} val {dates.iloc[k_tr].date()}..{dates.iloc[k_va - 1].date()} '
              f'test {dates.iloc[k_va].date()}..{dates.iloc[k_L - 1].date()} ({time.time() - t0:.0f}s)', flush=True)
        print('  test MSE h7: ' + ' '.join(f"{r['forecaster']}={r['mse']:.4f}" for r in frecs
                                           if r['fold'] == fold and r['h'] == 7), flush=True)

        def evaluate(meth, cfg, sp, cost):
            fc, pr = fcs.get(meth, (None, None))
            return {s: _run(per, pr, fc.stats if fc else None, cfg, s, W[sp], cost, carry) for s in a.symbols}

        cands = [('bh', 'bh', OverlayConfig('bh'), None)]
        for meth in a.forecasters:
            for fam in families:
                G = policy_grid(fam)
                scores = [np.mean([select_score(r['ret'], objective, rf) for r in evaluate(meth, cfg, 'val', 5.0).values()])
                          for cfg in G]
                i = int(np.argmax(scores))
                allscores.setdefault((meth, fam), []).append(scores)
                cands.append((meth, fam, G[i], float(scores[i])))
                chosen.append({'fold': fold, 'forecaster': meth, 'family': fam, 'cfg': G[i].to_dict(),
                               'val_mean_sharpe': float(scores[i])})
        bhres = {c: evaluate('bh', OverlayConfig('bh'), 'test', c) for c in (0.0, 5.0, 10.0)}

        def add_records(meth, fam, cfg, vs, cost, fold=fold):
            res = evaluate(meth, cfg, 'test', cost)
            port = np.mean([r['ret'] for r in res.values()], 0)
            rows = {s: metrics(r['ret'], r['pos'], r['trade'], rf=rf) for s, r in res.items()}
            rows['PORT'] = metrics(port, np.mean([r['pos'] for r in res.values()], 0),
                                   np.mean([r['trade'] for r in res.values()], 0), rf=rf)
            bport = np.mean([r['ret'] for r in bhres[cost].values()], 0)
            for s, m in rows.items():
                x = port if s == 'PORT' else res[s]['ret']; b = bport if s == 'PORT' else bhres[cost][s]['ret']
                vm = metrics(b * np.std(x) / np.std(b), rf=rf)  # B&H scaled to the strategy's realized vol
                records.append({'fold': fold, 'forecaster': meth, 'family': fam, 'cost_bps': cost, 'symbol': s,
                                'cfg': cfg.to_dict(), 'val_mean_sharpe': vs, **m,
                                'mdd_bh_vm': vm['mdd'], 'cagr_bh_vm': vm['cagr']})
            return res, port

        for meth, fam, cfg, vs in cands:
            for cost in (0.0, 5.0, 10.0):
                res, port = add_records(meth, fam, cfg, vs, cost)
                if cost == 5.0:
                    for s in a.symbols:
                        daily.setdefault((meth, fam, s), []).append(res[s]['ret'])
                    daily.setdefault((meth, fam, 'PORT'), []).append(port)
        for r in records:
            if r['fold'] == fold and r['cost_bps'] == 5.0 and r['symbol'] == 'PORT':
                print(f"    {r['forecaster']:8s} {r['family']:8s} PORT test sharpe {r['sharpe']:.3f} mdd {r['mdd']:.3f} "
                      f"expo {r['expo']:.2f} turn {r['turnover']:.1f}  cfg h{r['cfg']['horizon']} k{r['cfg']['target_k']} "
                      f"b{r['cfg']['band']} s{r['cfg']['smooth']} f{r['cfg']['floor']} hi{r['cfg']['high_mult']} "
                      f"dd{r['cfg']['dd_threshold']}", flush=True)
    # deployment default: the config with the best mean val score over ALL folds' val windows (all end before the
    # last fold's test starts), so it is evaluated on the last fold's test only.
    dflt = []
    for (meth, fam), sc in allscores.items():
        G = policy_grid(fam)
        if len(G) == 1:
            continue
        m = np.mean(sc, 0); i = int(np.argmax(m))
        dflt.append((float(m[i]), meth, fam, G[i]))
        for cost in (0.0, 5.0, 10.0):
            add_records(meth, fam + '_dflt', G[i], float(m[i]), cost)
    best = max(dflt, key=lambda x: x[0]) if dflt else None
    if best is not None:
        with open(os.path.join(a.out, 'default_policy.json'), 'w') as f:
            json.dump({'forecaster': best[1], 'family': best[2], 'val_mean_sharpe_all_folds': best[0],
                       **({'select': objective, 'rebalance': rebalance, 'cash_rate': rf,
                           'borrow_rate': float(getattr(a, 'borrow_rate', 0.0) or 0.0)} if carry or objective != 'sharpe' else {}),
                       'policy': best[3].to_dict(),
                       'per_forecaster': [{'forecaster': m_, 'family': f_, 'val': v_, 'policy': c_.to_dict()}
                                          for v_, m_, f_, c_ in sorted(dflt, key=lambda x: -x[0])]}, f, indent=1)
        print(f'val-selected default: {best[1]} {best[2]} {best[3]}', flush=True)
    with open(os.path.join(a.out, 'records.jsonl'), 'w') as f:
        for r in records:
            f.write(json.dumps(r, default=float) + '\n')
    with open(os.path.join(a.out, 'forecast_accuracy.jsonl'), 'w') as f:
        for r in frecs:
            f.write(json.dumps(r) + '\n')
    with open(os.path.join(a.out, 'chosen_policies.json'), 'w') as f:
        json.dump(chosen, f, indent=1)
    np.savez_compressed(os.path.join(a.out, 'daily_test_returns_5bp.npz'),
                        **{f'{m}|{fam}|{s}': np.concatenate(v) for (m, fam, s), v in daily.items()})
    # paired tests on the concatenated (disjoint) test periods, 5bp
    tests = []
    for fam in families:
        for s in a.symbols + ['PORT']:
            for meth, ref in TEST_PAIRS:
                ka = (meth, fam, s); kb = (ref, fam, s) if ref != 'bh' else ('bh', 'bh', s)
                if ka not in daily or kb not in daily:
                    continue
                x = np.concatenate(daily[ka]) - rf / ANN; y = np.concatenate(daily[kb]) - rf / ANN
                t = sharpe_diff_test(x, y, B=a.boot, seed=0)
                per_fold = [sharpe(u) - sharpe(v) for u, v in zip(daily[ka], daily[kb])]
                tests.append({'family': fam, 'symbol': s, 'a': meth, 'b': ref, **t, 'per_fold': per_fold})
    with open(os.path.join(a.out, 'sharpe_tests.json'), 'w') as f:
        json.dump(tests, f, indent=1)
    write_report(records, tests, frecs, a.out)
    print(f'done in {time.time() - t0:.0f}s -> {a.out}', flush=True)


def write_report(records, tests, frecs, out):
    df = pd.DataFrame(records)
    lines = ['# Risk overlay walk-forward (test periods, mean±std over folds)', '',
             '## Forecast accuracy (test, pooled symbols; QLIKE uses the train variance scale)', '',
             '| forecaster | h | MSE log-RV | MSE (decision bars) | QLIKE |', '|---|---|---|---|---|']
    fr = pd.DataFrame(frecs)
    for (m, h), g in fr.groupby(['forecaster', 'h'], sort=False):
        lines.append(f"| {m} | {h} | {g.mse.mean():.4f}±{g.mse.std(ddof=0):.4f} | {g.mse_dec.mean():.4f}±"
                     f"{g.mse_dec.std(ddof=0):.4f} | {g.qlike.mean():.4f}±{g.qlike.std(ddof=0):.4f} |")
    lines.append('')
    keys = ['cagr', 'vol', 'sharpe', 'sortino', 'mdd', 'mdd_bh_vm', 'calmar', 'turnover', 'expo']
    for sym in list(df['symbol'].unique()):
        lines += [f'## {sym} (5bp)', '', '| forecaster | policy | ' + ' | '.join(keys) + ' | drag5 | drag10 |',
                  '|' + '---|' * (len(keys) + 4)]
        d = df[df['symbol'] == sym]
        for (m, fam), g in d.groupby(['forecaster', 'family'], sort=False):
            g5 = g[g.cost_bps == 5.0]; g0 = g[g.cost_bps == 0.0].set_index('fold'); g10 = g[g.cost_bps == 10.0].set_index('fold')
            cells = []
            for k in keys:
                v = g5[k].values
                pct = k in ('cagr', 'vol', 'mdd', 'mdd_bh_vm')
                cells.append(f'{np.mean(v) * (100 if pct else 1):.{1 if pct or k == "turnover" else 2}f}±'
                             f'{np.std(v) * (100 if pct else 1):.{1 if pct or k == "turnover" else 2}f}')
            g5i = g5.set_index('fold')
            drag5 = (g0['cagr'] - g5i['cagr']).mean() * 100; drag10 = (g0['cagr'] - g10['cagr']).mean() * 100
            lines.append(f'| {m} | {fam} | ' + ' | '.join(cells) + f' | {drag5:.2f}pp | {drag10:.2f}pp |')
        lines.append('')
    lines += ['## Paired Sharpe difference (concatenated test days, 5bp, stationary bootstrap)', '',
              '| policy | symbol | A vs B | dSharpe | 95% CI | p | per-fold |', '|---|---|---|---|---|---|---|']
    for t in tests:
        lines.append(f"| {t['family']} | {t['symbol']} | {t['a']} vs {t['b']} | {t['dsharpe']:+.3f} | "
                     f"[{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}] | {t['p']:.3f} | "
                     + ' '.join(f'{x:+.2f}' for x in t['per_fold']) + ' |')
    with open(os.path.join(out, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


# ============================================================================================ deploy
# Recommended default (runs/risk, val-only selection): vol targeting, cap 1, h=30 forecast, target = 0.6 x train-median
# forecast vol, no-trade band 0.2, EMA smoothing 0.5. Chosen on val for both HAR and HGB; the forecaster defaults to
# HAR because HGB/ensemble forecasts are more accurate but did not improve overlay Sharpe (see README).
DEFAULT_POLICY = OverlayConfig('vt', 30, 0.6, 1.0, 0.0, 0.2, 0.5)
DEFAULT_METHOD = 'har'


def fit_main(a):
    frames = {s: load_bars(s, a.data_dir) for s in a.symbols}
    n = min(len(v) for v in frames.values())
    fc = VolForecaster(a.method, symbols=a.symbols).fit(frames, n)
    os.makedirs(a.out, exist_ok=True)
    fc.save(os.path.join(a.out, 'forecaster.pkl'))
    pol = OverlayConfig.from_dict(json.loads(a.policy)) if a.policy else DEFAULT_POLICY
    with open(os.path.join(a.out, 'policy.json'), 'w') as f:
        json.dump(pol.to_dict(), f, indent=1)
    print(json.dumps({'saved': a.out, 'train_info': fc.train_info, 'policy': pol.to_dict()}, indent=1))


def predict_latest(fc: VolForecaster, pol: OverlayConfig, sym: str, df: pd.DataFrame, history_days: int = 252) -> dict:
    """Forecast at the close of the latest bar + recommended exposure for the next open (no orders).
    Path-dependent state (smoothing, band, drawdown brake) comes from replaying the overlay over ``history_days``."""
    pr = fc.predict_one(sym, df)
    P = periods(df)
    j = list(fc.horizons).index(pol.horizon)
    ov = RiskOverlay(pol, fc.stats[sym])
    lv = pr[P['last'].values, j]
    raw = ov.raw_target(lv)
    K = len(P)
    k0 = max(1, K - history_days)
    sim = simulate(P['gap'].values, P['intra'].values, raw, ov, 5.0, k0, K, next_decision=True)
    current = float(sim['pos'][-1]) if len(sim['pos']) else 0.0
    nxt = sim['next_pos']
    last_bar = df['Date'].iloc[-1]
    out = {'symbol': sym, 'last_bar_utc': str(last_bar), 'last_close': float(df['close'].iloc[-1]),
           'complete_day': bool(P['last'].iloc[-1] == len(df) - 1),
           'forecast_logrv': {f'h{h}': float(pr[-1, i]) for i, h in enumerate(fc.horizons)},
           'forecast_ann_vol': {f'h{h}': float(fc.annual_vol(sym, pr[-1, i], h)) for i, h in enumerate(fc.horizons)},
           'train_median_ann_vol': float(fc.annual_vol(sym, fc.stats[sym][pol.horizon]['median'], pol.horizon)),
           'target_ann_vol': (float(pol.target_k * fc.annual_vol(sym, fc.stats[sym][pol.horizon]['median'], pol.horizon))
                              if pol.policy in ('vt', 'combo') else None),
           'regime': ['low', 'mid', 'high'][int(ov.regime(lv[-1:])[0])] if pol.policy != 'bh' else None,
           'raw_target': float(raw[-1]), 'current_exposure_sim': current, 'sim_drawdown': float(sim['drawdown']), 'recommended_exposure': float(nxt),
           'execute': 'next session open', 'policy': pol.to_dict()}
    return out


def predict_main(a):
    fc = VolForecaster.load(os.path.join(a.model, 'forecaster.pkl'))
    pp = os.path.join(a.model, 'policy.json')
    pol = OverlayConfig.from_dict(json.load(open(pp))) if os.path.exists(pp) else DEFAULT_POLICY
    res = []
    spy = sorted(glob.glob(os.path.join(ROOT, 'data', 'exog', 'alpaca', 'SPY_1h_alpaca_*.csv')))
    spy_last = pd.read_csv(spy[-1], usecols=['Date'])['Date'].iloc[-1] if spy else None
    for s in (a.symbols or fc.symbols):
        df = load_bars(s, a.data_dir)
        r = predict_latest(fc, pol, s, df)
        if fc.use_exog and spy_last is not None and pd.Timestamp(spy_last) < df['Date'].iloc[-1]:
            r['warning'] = f'exog cache older than price data (SPY last {spy_last}); refresh: python -m data.exog fetch'
        res.append(r)
    out = {'model_train_info': fc.train_info, 'disclaimer': 'research output, not investment advice; no orders sent',
           'results': res}
    print(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m model.risk', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('backtest')
    b.add_argument('--data-dir', default=DEFAULT_DATA_DIR)
    b.add_argument('--symbols', nargs='+', default=SYMS)
    b.add_argument('--folds', type=int, default=3)
    b.add_argument('--forecasters', nargs='+', default=list(METHODS), choices=ALL_METHODS)
    b.add_argument('--boot', type=int, default=4000)
    b.add_argument('--out', default=os.path.join(ROOT, 'runs', 'risk'))
    b.add_argument('--families', nargs='+', default=None, choices=FAMILIES + ['vt_default', 'bh'],
                   help=f'policy families (default {FAMILIES})')
    b.add_argument('--select', default='sharpe', choices=SELECT_OBJECTIVES,
                   help='validation objective for the policy grid (mean over symbols; default sharpe)')
    b.add_argument('--rebalance', default='daily', choices=('daily', 'bar'),
                   help='decide once per day (last bar) or at every 1h bar (metrics on daily-aggregated returns)')
    b.add_argument('--cash-rate', type=float, default=0.0,
                   help='annual yield on uninvested cash (1 - exposure); also the Sharpe/Sortino risk-free rate')
    b.add_argument('--borrow-rate', type=float, default=0.0, help='annual cost on levered exposure (exposure - 1)')
    f = sub.add_parser('fit')
    f.add_argument('--data-dir', default=DEFAULT_DATA_DIR)
    f.add_argument('--symbols', nargs='+', default=SYMS)
    f.add_argument('--method', default=DEFAULT_METHOD, choices=ALL_METHODS)
    f.add_argument('--policy', default=None, help='OverlayConfig as JSON (default: DEFAULT_POLICY)')
    f.add_argument('--out', default=os.path.join(ROOT, 'checkpoints', 'risk'))
    p = sub.add_parser('predict')
    p.add_argument('--model', default=os.path.join(ROOT, 'checkpoints', 'risk'))
    p.add_argument('--data-dir', default=DEFAULT_DATA_DIR)
    p.add_argument('--symbols', nargs='*', default=None)
    a = ap.parse_args(argv)
    return {'backtest': backtest_main, 'fit': fit_main, 'predict': predict_main}[a.cmd](a)


if __name__ == '__main__':
    main()
