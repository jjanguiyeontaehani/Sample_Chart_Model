"""GPU window gather for multi-symbol sliding-window training (no per-window materialization).

Per-symbol feature arrays (n_s, F) are concatenated once into one device tensor ``base`` (N, F) with per-symbol
row offsets. A sample is the *global start row* of its window; a batch is ``base[start[:, None] + arange(W)]``
gathered on the device, so memory is O(N * F) instead of O(n_samples * W * F) and there is no host->device copy per
batch (indices live on the device; an epoch order is uploaded once per epoch at most).

``starts(ranges)`` builds the start index for windows whose *last* (decision) row t lies in [lo, hi) of a symbol,
with t - W + 1 >= the symbol's first row (windows never cross symbols). By default the input window may look back
before ``lo`` (causal context from the previous split, the same rule as ``scripts/vol_exp.py``); ``strict=True``
also requires t - W + 1 >= lo so a window never crosses the split start. Target purging (label window inside the
split) is the caller's job (``hi``) -- targets are per row (``tgt``) and gathered at ``start + W - 1``.

    G = WindowGather([X_aapl, X_msft], W=64, device='cuda', targets=[Y_aapl, Y_msft])
    s = G.starts([(0, 300, 9000), (1, 300, 9000)])
    for pos, x, y in G.batches(s, 512, order=G.permutation(len(s), gen)):
        ...
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

DTYPES = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}


class WindowGather:
    def __init__(self, features: Sequence[np.ndarray], W: int, device='cpu', dtype='fp32',
                 targets: Optional[Sequence[np.ndarray]] = None):
        self.W, self.device = int(W), torch.device(device)
        self.dtype = DTYPES[dtype] if isinstance(dtype, str) else dtype
        lens = [len(x) for x in features]
        self.lengths = np.asarray(lens, np.int64)
        self.offsets = np.r_[0, np.cumsum(self.lengths)].astype(np.int64)   # symbol i rows: [off[i], off[i+1])
        # one contiguous (N, F) tensor; built per symbol on the device to keep the host peak at one symbol
        F = features[0].shape[1]
        self.base = torch.empty((int(self.offsets[-1]), F), dtype=self.dtype, device=self.device)
        for i, x in enumerate(features):
            self.base[self.offsets[i]:self.offsets[i + 1]] = torch.as_tensor(np.asarray(x, np.float32)).to(
                self.device, self.dtype)
        self.tgt = None
        if targets is not None:
            K = np.asarray(targets[0]).reshape(lens[0], -1).shape[1]
            self.tgt = torch.empty((int(self.offsets[-1]), K), dtype=torch.float32, device=self.device)
            for i, y in enumerate(targets):
                self.tgt[self.offsets[i]:self.offsets[i + 1]] = torch.as_tensor(
                    np.asarray(y, np.float32).reshape(lens[i], -1)).to(self.device)
        self.ar = torch.arange(self.W, device=self.device, dtype=torch.int64)

    # ------------------------------------------------------------------------------------------- indices
    def starts(self, ranges: Iterable[Tuple[int, int, int]], strict: bool = False, as_tensor: bool = True):
        """Global window-start rows for decision rows t in [lo, hi) of symbol ``sym`` (``ranges`` = (sym, lo, hi)
        in that symbol's local row index), in the given order. Windows never start before the symbol's row 0
        (or before ``lo`` when ``strict``) and never end at or after the symbol's last row + 1."""
        out = []
        for sym, lo, hi in ranges:
            n = int(self.lengths[sym])
            first = max(int(lo), self.W - 1 + (int(lo) if strict else 0))
            t = np.arange(first, min(int(hi), n), dtype=np.int64)
            out.append(t - self.W + 1 + self.offsets[sym])
        s = np.concatenate(out) if out else np.zeros(0, np.int64)
        return torch.as_tensor(s, device=self.device) if as_tensor else s

    def locate(self, starts) -> Tuple[np.ndarray, np.ndarray]:
        """(symbol, local decision row) of global window starts (host arrays)."""
        s = starts.cpu().numpy() if torch.is_tensor(starts) else np.asarray(starts)
        sym = np.searchsorted(self.offsets, s, side='right') - 1
        return sym, s - self.offsets[sym] + self.W - 1

    def check(self, starts) -> bool:
        """Every window lies inside one symbol's rows."""
        s = starts.cpu().numpy() if torch.is_tensor(starts) else np.asarray(starts)
        sym = np.searchsorted(self.offsets, s, side='right') - 1
        return bool(np.all((sym >= 0) & (s >= self.offsets[sym]) & (s + self.W <= self.offsets[sym + 1])))

    # ------------------------------------------------------------------------------------------- gather
    def windows(self, starts: torch.Tensor) -> torch.Tensor:
        """(B, W, F) input windows (float32 for the model unless the base is already fp32)."""
        x = self.base[starts[:, None] + self.ar]
        return x if x.dtype == torch.float32 else x.float()

    def targets(self, starts: torch.Tensor) -> torch.Tensor:
        return self.tgt[starts + (self.W - 1)]

    def permutation(self, n: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Device-side random order (``generator`` must live on the same device)."""
        return torch.randperm(n, generator=generator, device=self.device)

    def batches(self, starts: torch.Tensor, batch_size: int, order: Optional[torch.Tensor] = None):
        """Yield (pos, x, y): pos = device positions into ``starts`` (B,), x = (B, W, F), y = targets or None."""
        n = int(starts.shape[0])
        for i in range(0, n, batch_size):
            pos = (order[i:i + batch_size] if order is not None
                   else torch.arange(i, min(i + batch_size, n), device=self.device))
            s = starts[pos]
            yield pos, self.windows(s), (self.targets(s) if self.tgt is not None else None)

    def nbytes(self) -> int:
        n = self.base.numel() * self.base.element_size()
        return n + (self.tgt.numel() * 4 if self.tgt is not None else 0)


def materialize(features: Sequence[np.ndarray], W: int, ranges, strict: bool = False) -> np.ndarray:
    """Reference (host) implementation: every window copied out, same order as ``WindowGather.starts``."""
    out = []
    for sym, lo, hi in ranges:
        x = np.asarray(features[sym], np.float32)
        first = max(int(lo), W - 1 + (int(lo) if strict else 0))
        for t in range(first, min(int(hi), len(x))):
            out.append(x[t - W + 1:t + 1])
    return np.stack(out) if out else np.zeros((0, W, np.asarray(features[0]).shape[1]), np.float32)


class MaterializedWindows:
    """Benchmark / reference: every window copied once into a (n_samples, W, F) device tensor; ``batches`` takes
    positions 0..n-1 (``arange``) as the index, so it plugs in where ``WindowGather`` does."""

    def __init__(self, windows: torch.Tensor):
        self.win = windows
        self.device = windows.device

    def batches(self, idx: torch.Tensor, batch_size: int, order: Optional[torch.Tensor] = None):
        n = int(idx.shape[0])
        for i in range(0, n, batch_size):
            pos = (order[i:i + batch_size] if order is not None
                   else torch.arange(i, min(i + batch_size, n), device=self.device))
            yield pos, self.win[idx[pos]], None

    def nbytes(self) -> int:
        return self.win.numel() * self.win.element_size()


def peak_rss_mb() -> float:
    """Peak resident set of this process in MB (Windows: PeakWorkingSetSize; else ru_maxrss)."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [('cb', wt.DWORD), ('PageFaultCount', wt.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t),
                        ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                        ('PeakPagefileUsage', ctypes.c_size_t)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL('kernel32')
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError('GetProcessMemoryInfo')
        return c.PeakWorkingSetSize / 2 ** 20
    except Exception:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
