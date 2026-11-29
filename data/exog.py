"""Exogenous (causal) features for the hourly Alpaca series: market ETFs, daily VIX family, event calendar.

Fetch raw data once (cached under git-ignored ``data/exog/``)::

    python -m data.exog fetch --env-file <path/to/.env>     # Alpaca ETFs (same fetcher/convention) + yfinance

Then ``build_exog(timestamps, symbol, target_close)`` returns a DataFrame aligned row-by-row with the
target symbol's bars (``Date`` = naive UTC bar start, floored to the hour, 09:30-anchored; see
``data/fetch_alpaca.py``). Every feature at row t uses only information available at the *close* of bar t:

* ETF bars: same bar label = same 1h interval as the target bar, so the bar-t close is known at decision time.
  Missing ETF bars (illiquid UUP/VIXY hours) are forward-filled (=zero return), never back-filled.
* Daily ^VIX / ^VIX9D / ^VIX3M (yfinance closes): **lagged one trading day** -- a bar on NY date D only sees
  the close of the last trading date strictly before D (the daily close is published after 16:00 ET).
* Event calendar (only dates scheduled in advance):
  - FOMC: scheduled statement days 2016-2026 (federalreserve.gov FOMC calendars; unscheduled meetings such as
    2020-03-03 / 2020-03-15 are excluded; the scheduled 2020-03-18 meeting was replaced and is excluded too).
  - CPI: BLS CPI release dates (bls.gov/bls/news-release/cpi.htm archive via web.archive.org snapshot 2026-10;
    includes the shutdown-shifted 2025-10-24 / 2025-12-18 releases; the Oct-2025 CPI was cancelled). The
    08:30 ET release happens before the open.
  - Earnings: yfinance ``get_earnings_dates`` for AAPL/GOOGL (covers 2016-2026). After-close reports (>=16:00 ET)
    move to the next trading day as the "reaction day". QQQ/TQQQ use the nearer of AAPL/GOOGL.
    Earnings dates are announced ~2-4 weeks ahead, so ``days_to_next`` is capped at 15 trading days.
  Features per event type: is-event-day, trading days to next event (capped), trading days since last (capped).
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

EXOG_DIR = os.path.join(os.path.dirname(__file__), 'exog')
ETFS = ['SPY', 'QQQ', 'IWM', 'TLT', 'HYG', 'UUP', 'GLD', 'XLK', 'VIXY']
VIX_TICKERS = ['^VIX', '^VIX9D', '^VIX3M']
MARKET_TZ = 'America/New_York'

# Scheduled FOMC statement dates (second day of each scheduled meeting). Source: federalreserve.gov
# "Meeting calendars and information" (fomccalendars.htm and historical year pages).
FOMC_DATES = """
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
""".split()

# BLS CPI release dates (from the cpi_MMDDYYYY.htm links of the BLS CPI news-release archive).
CPI_DATES = """
2015-12-15 2016-01-20 2016-02-19 2016-03-16 2016-04-14 2016-05-17 2016-06-16 2016-07-15 2016-08-16 2016-09-16
2016-10-18 2016-11-17 2016-12-15 2017-01-18 2017-02-15 2017-03-15 2017-04-14 2017-05-12 2017-06-14 2017-07-14
2017-08-11 2017-09-14 2017-10-13 2017-11-15 2017-12-13 2018-01-12 2018-02-14 2018-03-13 2018-04-11 2018-05-10
2018-06-12 2018-07-12 2018-08-10 2018-09-13 2018-10-11 2018-11-14 2018-12-12 2019-01-11 2019-02-13 2019-03-12
2019-04-10 2019-05-10 2019-06-12 2019-07-11 2019-08-13 2019-09-12 2019-10-10 2019-11-13 2019-12-11 2020-01-14
2020-02-13 2020-03-11 2020-04-10 2020-05-12 2020-06-10 2020-07-14 2020-08-12 2020-09-11 2020-10-13 2020-11-12
2020-12-10 2021-01-13 2021-02-10 2021-03-10 2021-04-13 2021-05-12 2021-06-10 2021-07-13 2021-08-11 2021-09-14
2021-10-13 2021-11-10 2021-12-10 2022-01-12 2022-02-10 2022-03-10 2022-04-12 2022-05-11 2022-06-10 2022-07-13
2022-08-10 2022-09-13 2022-10-13 2022-11-10 2022-12-13 2023-01-12 2023-02-14 2023-03-14 2023-04-12 2023-05-10
2023-06-13 2023-07-12 2023-08-10 2023-09-13 2023-10-12 2023-11-14 2023-12-12 2024-01-11 2024-02-13 2024-03-12
2024-04-10 2024-05-15 2024-06-12 2024-07-11 2024-08-14 2024-09-11 2024-10-10 2024-11-13 2024-12-11 2025-01-15
2025-02-12 2025-03-12 2025-04-10 2025-05-13 2025-06-11 2025-07-15 2025-08-12 2025-09-11 2025-10-24 2025-12-18
2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12 2026-09-11 2026-10-14
""".split()


# ----------------------------------------------------------------------------------------------- fetch
def fetch(env_file: str, start='2016-01-01', end='today', alpaca=True):
    os.makedirs(EXOG_DIR, exist_ok=True)
    if alpaca:
        subprocess.run([sys.executable, '-m', 'data.fetch_alpaca', '--symbols', *[e for e in ETFS if e != 'QQQ'],
                        '--start', start, '--end', end, '--out', os.path.join(EXOG_DIR, 'alpaca'),
                        '--env-file', env_file], check=True)
    import yfinance as yf
    for t in VIX_TICKERS:
        d = yf.download(t, start='2015-11-01', interval='1d', progress=False, auto_adjust=False)
        d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
        d[['Close']].to_csv(os.path.join(EXOG_DIR, f"{t.strip('^')}_daily.csv"))
    fetch_earnings(['AAPL', 'GOOGL'], refresh=True)


def fetch_earnings(symbols, limit: int = 100, refresh: bool = False) -> dict:
    """yfinance ``get_earnings_dates`` per symbol -> ``data/exog/earnings_<SYM>.csv`` (cached; ``refresh`` re-downloads).
    ETFs / symbols without earnings get no file. Returns {symbol: n_rows or error string}."""
    import yfinance as yf
    os.makedirs(EXOG_DIR, exist_ok=True)
    out = {}
    for s in symbols:
        f = os.path.join(EXOG_DIR, f'earnings_{s}.csv')
        if os.path.exists(f) and not refresh:
            out[s] = len(pd.read_csv(f)); continue
        try:
            e = yf.Ticker(s).get_earnings_dates(limit=limit)
        except Exception as ex:  # ETFs raise / return None
            out[s] = f'error: {type(ex).__name__}'; continue
        if e is None or len(e) == 0:
            out[s] = 'none'; continue
        e.index.name = 'when'
        e.to_csv(f); out[s] = len(e)
    return out


# ---------------------------------------------------------------------------------------------- helpers
def _ny(ts_naive_utc: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_naive_utc).dt.tz_localize('UTC').dt.tz_convert(MARKET_TZ)


def _load_close(sym: str, grid: pd.Index, data_dirs) -> pd.Series:
    for d in data_dirs:
        f = sorted(glob.glob(os.path.join(d, f'{sym}_1h_alpaca_*.csv')))
        if f:
            df = pd.read_csv(f[-1], usecols=['Date', 'close'])
            s = df.set_index(pd.to_datetime(df['Date']))['close']
            return s.reindex(grid).ffill()
    raise FileNotFoundError(f'{sym}: no cached 1h file in {data_dirs}')


def _event_feats(day: pd.Series, trading_days: pd.DatetimeIndex, events, cap: int, prefix: str,
                 cap_next: int | None = None) -> pd.DataFrame:
    """Per-bar: is event day, trading days to next / since last event (capped). ``day`` = NY date per bar."""
    td = pd.DatetimeIndex(sorted(set(trading_days)))
    ev = pd.DatetimeIndex(sorted(set(pd.to_datetime(events))))
    # map each event to a trading-day ordinal (events on non-trading days snap to the next trading day)
    ev_pos = np.unique(np.searchsorted(td.values, ev.values))
    pos = np.searchsorted(td.values, pd.to_datetime(day).values)
    nxt_i = np.searchsorted(ev_pos, pos, side='left')
    nxt = np.where(nxt_i < len(ev_pos), ev_pos[np.minimum(nxt_i, len(ev_pos) - 1)] - pos, 10 ** 6)
    prv_i = np.searchsorted(ev_pos, pos, side='right') - 1
    prv = np.where(prv_i >= 0, pos - ev_pos[np.maximum(prv_i, 0)], 10 ** 6)
    cn = cap if cap_next is None else cap_next
    return pd.DataFrame({f'{prefix}_today': (nxt == 0).astype(float),
                         f'{prefix}_to_next': np.minimum(nxt, cn) / cn,
                         f'{prefix}_since': np.minimum(prv, cap) / cap})


def _earnings_days(sym: str, trading_days: pd.DatetimeIndex):
    f = os.path.join(EXOG_DIR, f'earnings_{sym}.csv')
    e = pd.read_csv(f)
    w = pd.to_datetime(e['when'], utc=True).dt.tz_convert(MARKET_TZ)
    td = pd.DatetimeIndex(sorted(set(trading_days)))
    out = []
    for t in w:
        d = pd.Timestamp(t.date())
        if t.hour >= 16:  # after close -> reaction next trading day
            i = np.searchsorted(td.values, d.to_datetime64(), side='right')
            if i < len(td):
                d = td[i]
        out.append(d)
    return out


# ------------------------------------------------------------------------------------------------ build
def build_exog(timestamps, symbol: str, target_close: np.ndarray, data_dirs=None,
               earnings: str = 'proxy') -> pd.DataFrame:
    """``earnings='proxy'`` (default, original behaviour): AAPL/GOOGL use their own dates, every other symbol the
    union of AAPL+GOOGL dates. ``'own'``: every symbol with a cached ``earnings_<SYM>.csv`` (``python -m data.exog
    earnings``) uses its own dates; symbols without one (ETFs) keep the AAPL+GOOGL proxy."""
    data_dirs = data_dirs or [os.path.join(EXOG_DIR, 'alpaca'), os.path.join(os.path.dirname(__file__), 'alpaca')]
    grid = pd.DatetimeIndex(pd.to_datetime(pd.Series(timestamps)))
    ny = _ny(pd.Series(grid))
    day = ny.dt.tz_localize(None).dt.normalize()
    lc_t = np.log(np.asarray(target_close, dtype=float))
    r_t = np.r_[0.0, np.diff(lc_t)]
    F = {}

    def roll_sum(x, w):
        c = np.cumsum(np.r_[0.0, x])
        o = np.full(len(x), np.nan)
        o[w - 1:] = c[w:] - c[:-w]
        return o

    rets = {}
    for e in ETFS:
        lc = np.log(_load_close(e, grid, data_dirs).values)
        r = np.r_[0.0, np.diff(lc)]
        r = np.nan_to_num(r)
        rets[e] = r
        F[f'{e}_r1'] = r
        F[f'{e}_r7'] = roll_sum(r, 7)
        F[f'{e}_lrv7'] = 0.5 * np.log(roll_sum(r ** 2, 7) + 1e-8)
        if e in ('SPY', 'TLT', 'VIXY', 'HYG'):
            F[f'{e}_r35'] = roll_sum(r, 35)
            F[f'{e}_lrv35'] = 0.5 * np.log(roll_sum(r ** 2, 35) + 1e-8)
    for w in (35,):
        F[f'rs_spy_{w}'] = roll_sum(r_t, w) - roll_sum(rets['SPY'], w)
        F[f'rs_xlk_{w}'] = roll_sum(r_t, w) - roll_sum(rets['XLK'], w)
    rt = pd.Series(r_t)
    for e in ('SPY', 'TLT', 'VIXY'):
        F[f'corr_{e}_35'] = rt.rolling(35).corr(pd.Series(rets[e])).values
    F['corr_spy_tlt_147'] = pd.Series(rets['SPY']).rolling(147).corr(pd.Series(rets['TLT'])).values
    br = np.stack([roll_sum(rets[e], 7) > 0 for e in ('SPY', 'QQQ', 'IWM', 'XLK', 'HYG')], 1)
    F['breadth7'] = br.mean(1)
    F['credit_r35'] = F['HYG_r35'] - F['TLT_r35']

    # daily VIX family, lagged one trading day
    vix = {}
    for t in VIX_TICKERS:
        d = pd.read_csv(os.path.join(EXOG_DIR, f"{t.strip('^')}_daily.csv"), index_col=0, parse_dates=True)['Close']
        d = d.dropna()
        prev = pd.DataFrame({'day': d.index + pd.Timedelta(days=1), 'v': d.values})  # usable from the next day
        s = pd.merge_asof(pd.DataFrame({'day': day.values}), prev, on='day', direction='backward')['v'].values
        vix[t] = np.log(s)
    F['lvix'] = vix['^VIX']
    F['vix_ts_9d'] = vix['^VIX9D'] - vix['^VIX']
    F['vix_ts_3m'] = vix['^VIX3M'] - vix['^VIX']
    lv = pd.Series(vix['^VIX'])
    F['lvix_chg5d'] = lv - lv.shift(35)
    # VIX-implied hourly vol vs realized (variance risk premium-ish): log(VIX/100/sqrt(252*7)) - own lrv35
    F['vix_minus_rv35'] = vix['^VIX'] - np.log(100 * np.sqrt(252 * 7)) - 0.5 * np.log(roll_sum(r_t ** 2, 35) / 35 + 1e-10)

    trading_days = pd.DatetimeIndex(day.unique())
    ev = [_event_feats(day, trading_days, FOMC_DATES, 30, 'fomc'),
          _event_feats(day, trading_days, CPI_DATES, 30, 'cpi')]
    own = earnings == 'own' and os.path.exists(os.path.join(EXOG_DIR, f'earnings_{symbol}.csv'))
    if symbol in ('AAPL', 'GOOGL') or own:
        ed = _earnings_days(symbol, trading_days)
    else:
        ed = _earnings_days('AAPL', trading_days) + _earnings_days('GOOGL', trading_days)
    ev.append(_event_feats(day, trading_days, ed, 60, 'earn', cap_next=15))
    out = pd.concat([pd.DataFrame(F)] + ev, axis=1)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fetch', 'earnings'])
    ap.add_argument('--symbols', nargs='*', default=None, help='earnings: symbols (default: model.pooled.UNIVERSE)')
    ap.add_argument('--refresh', action='store_true')
    ap.add_argument('--env-file', default='.env')
    ap.add_argument('--end', default='today')
    ap.add_argument('--skip-alpaca', action='store_true', help='only refresh the yfinance downloads')
    a = ap.parse_args()
    if a.cmd == 'earnings':
        if a.symbols:
            syms = a.symbols
        else:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'))
            from pooled import UNIVERSE as syms
        for k, v in fetch_earnings(syms, refresh=a.refresh).items():
            print(k, v)
    else:
        fetch(a.env_file, end=a.end, alpaca=not a.skip_alpaca)
