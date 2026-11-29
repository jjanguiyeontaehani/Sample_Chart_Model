"""Triple-barrier labelling (moved out of ``parse_chart.ipynb``).

Labels and ``tb_return`` are *targets*: each row ``i`` is labelled from
``close[i]`` and the future bars ``close[i+1 .. i+horizon]`` of the same series.
They must never be used as model input features.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def triple_barrier_labels(
    close,
    pt,
    sl,
    horizon: int,
    mark_incomplete: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(labels, tb_return)`` for each bar of ``close``.

    For bar ``i`` with ``current = close[i]`` the bars ``close[i+1 .. i+horizon]`` are scanned:

    - upper barrier ``close >= current * (1 + pt)`` hit first -> label ``+1``
    - lower barrier ``close <= current * (1 - sl)`` hit first -> label ``-1``
      (if both are hit on the same bar the lower barrier wins, as in the notebook)
    - neither hit within ``horizon`` -> label ``0``

    ``tb_return`` is the price ratio ``close[hit] / current`` at the first barrier hit, or
    ``close[i + horizon] / current`` when no barrier is hit.  (The notebook version forgot
    ``/ current`` in the "both barriers hit" branch and returned a raw price there.)

    Near the end of the series fewer than ``horizon`` future bars exist.  With
    ``mark_incomplete=False`` the missing bars are padded with the last close (notebook
    behaviour, integer labels).  With ``mark_incomplete=True`` rows whose outcome is not yet
    known (no barrier hit in the available bars and fewer than ``horizon`` future bars) get
    ``NaN`` label and ``NaN`` tb_return, and labels are returned as float.

    ``pt`` / ``sl`` are fractions (scalars) or per-row arrays of length ``len(close)``
    (e.g. from ``volatility_barriers``). Rows with a non-finite per-row barrier get ``NaN``
    label / tb_return (``mark_incomplete=True`` required in that case).
    """
    close = np.asarray(close, dtype=np.float64)
    if close.ndim != 1:
        raise ValueError(f"close must be 1-D, got shape {close.shape}")
    horizon = int(horizon)
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    n = len(close)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64 if mark_incomplete else np.int64)
        return empty, np.zeros(0, dtype=np.float64)

    # future[i, j] = close[i + j + 1]; NaN where it does not exist.
    future = np.full((n, horizon), np.nan, dtype=np.float64)
    for j in range(horizon):
        future[: max(n - j - 1, 0), j] = close[j + 1:]
    available = np.isfinite(future)
    if not mark_incomplete:
        future = np.where(available, future, close[-1])
        available = np.ones_like(available)

    pt = np.broadcast_to(np.asarray(pt, dtype=np.float64), (n,))
    sl = np.broadcast_to(np.asarray(sl, dtype=np.float64), (n,))
    undefined = ~(np.isfinite(pt) & np.isfinite(sl))
    if undefined.any() and not mark_incomplete:
        raise ValueError("non-finite per-row barriers need mark_incomplete=True")

    current = close[:, None]
    with np.errstate(invalid="ignore"):
        hit_pt = available & (future >= current * (1.0 + pt[:, None]))
        hit_sl = available & (future <= current * (1.0 - sl[:, None]))
    hit_pt_any = hit_pt.any(axis=1)
    hit_sl_any = hit_sl.any(axis=1)
    first_pt = np.where(hit_pt_any, np.argmax(hit_pt, axis=1), horizon)
    first_sl = np.where(hit_sl_any, np.argmax(hit_sl, axis=1), horizon)

    rows = np.arange(n)
    labels = np.zeros(n, dtype=np.float64)
    tb_return = np.full(n, np.nan, dtype=np.float64)

    pt_first = hit_pt_any & (first_pt < first_sl)
    sl_first = hit_sl_any & ~pt_first
    none_hit = ~hit_pt_any & ~hit_sl_any

    labels[pt_first] = 1.0
    tb_return[pt_first] = future[rows[pt_first], first_pt[pt_first]] / close[pt_first]
    labels[sl_first] = -1.0
    tb_return[sl_first] = future[rows[sl_first], first_sl[sl_first]] / close[sl_first]
    tb_return[none_hit] = future[rows[none_hit], horizon - 1] / close[none_hit]

    if mark_incomplete:
        complete = available[:, -1]
        unknown = none_hit & ~complete
        unknown |= undefined
        labels[unknown] = np.nan
        tb_return[unknown] = np.nan
        return labels, tb_return
    return labels.astype(np.int64), tb_return


def volatility_barriers(close, horizon: int, window: int = 50, k_pt: float = 1.0, k_sl: float = 1.0):
    """Per-row ``(pt, sl)`` fractions ``k * sigma_t * sqrt(horizon)``.

    ``sigma_t`` is the sample std of the ``window`` log returns ``log(close[j]/close[j-1])``
    for ``j = t-window+1 .. t``, i.e. only bars up to and including the decision bar ``t``
    (causal; nothing after ``t`` is used). The first ``window`` rows have no estimate -> NaN.
    """
    close = np.asarray(close, dtype=np.float64)
    window = int(window)
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    log_ret = np.full(len(close), np.nan)
    log_ret[1:] = np.log(close[1:] / close[:-1])
    sigma = np.full(len(close), np.nan)
    if len(close) > window:
        # rolling std over log_ret[t-window+1 .. t] (sliding window view, ddof=1)
        from numpy.lib.stride_tricks import sliding_window_view

        sigma[window:] = sliding_window_view(log_ret[1:], window).std(axis=1, ddof=1)
    scale = sigma * np.sqrt(float(horizon))
    return float(k_pt) * scale, float(k_sl) * scale
