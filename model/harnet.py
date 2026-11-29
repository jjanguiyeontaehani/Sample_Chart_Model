"""HARNet-style log-realized-vol regressor (opt-in forecaster for ``model/risk.py``: methods 'harnet', 'harnet_x').

    p(x) = OLS-HAR(x_lin) + g(z_lin, seq)          (all in log-vol units ``0.5 * log RV``)

* ``x_lin``: the HAR / HAR-X design of ``risk.VolForecaster`` (log RV over 7/35/147 bars = day/week/month at bar
  resolution, time-of-day dummies, first/last flags, symbol dummies, optional exogenous columns).
* The linear part is a ``Linear`` layer whose weights are **initialised from the OLS fit** on the training rows
  (re-parametrised on the train-standardised inputs, which is exactly equivalent), and ``g`` is a small residual
  net whose output layer is **zero-initialised**: at step 0 the network reproduces the fitted (log-)HAR forecast.
* ``arch='mlp'``: g = MLP(z_lin). ``arch='tcn'``: g = MLP([z_lin, TCN(seq)]) where ``seq`` = the last ``n_seq``
  per-bar log|r| values (oldest first) through a dilated causal conv stack (kernel 2, dilations 1, 2, 4, ...),
  as in HAR-Net (Reisenhofer et al. 2022).
* Loss: MSE on log-vol (default, ``loss='mse'``) or QLIKE on variances, ``rv2 / f2 - log(rv2 / f2) - 1`` with
  ``f2 = exp(2 p)`` (``loss='qlike'``; it was worse on val, so it is opt-in). Early stopping on the validation loss
  of the same kind (or ``stop_metric``); the best epoch's weights are kept.
* Scaling uses training rows only. Optional per-row affine target map ``p = off + scl * out`` (per-symbol target
  normalisation in ``risk.VolForecaster``); the OLS init is then fitted on the normalised target.
* GPU if available, CPU fallback. The fitted object is converted to plain numpy (``to_state``) for pickling, so
  checkpoints do not depend on this module's import path.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

EPS = 1e-8
DEFAULTS = dict(arch='mlp', hidden=64, depth=2, dropout=0.3, n_seq=0, tcn_channels=16, loss='mse', lr=3e-4,
                weight_decay=1e-2, epochs=60, patience=6, batch_size=2048, seed=0, train_linear=True, device=None,
                stop_metric=None,
                max_rows=None)


def qlike(rv2, logvol):
    """Mean QLIKE of variance ``rv2`` vs the forecast variance ``exp(2 * logvol)`` (numpy)."""
    rv2 = np.asarray(rv2, float) + EPS; u = np.log(rv2) - 2 * np.asarray(logvol, float)
    return float(np.mean(np.exp(u) - u - 1))


def _torch_loss(kind, p, y, lrv2):
    import torch
    if kind == 'mse':
        return torch.mean((p - y) ** 2)
    u = lrv2 - 2 * p                          # log(rv2 / f2)
    return torch.mean(torch.exp(u) - u - 1)


def _build(n_lin, n_seq, cfg):
    import torch
    import torch.nn as nn

    class TCN(nn.Module):
        def __init__(s, ch, n):
            super().__init__()
            dil, layers, c_in = 1, [], 1
            while dil < n:
                layers.append(nn.Conv1d(c_in, ch, 2, dilation=dil)); c_in = ch; dil *= 2
            s.convs = nn.ModuleList(layers)

        def forward(s, x):                    # x (B, T) oldest -> newest; causal left padding
            h = x[:, None, :]
            for c in s.convs:
                h = torch.relu(c(nn.functional.pad(h, (c.dilation[0], 0))))
            return h[:, :, -1]

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.lin = nn.Linear(n_lin, 1)
            s.tcn = TCN(cfg['tcn_channels'], n_seq) if (cfg['arch'] == 'tcn' and n_seq > 1) else None
            d_in = n_lin + (cfg['tcn_channels'] if s.tcn is not None else 0)
            blocks, d = [], d_in
            for _ in range(int(cfg['depth'])):
                blocks += [nn.Linear(d, cfg['hidden']), nn.GELU(), nn.Dropout(cfg['dropout'])]; d = cfg['hidden']
            s.body = nn.Sequential(*blocks)
            s.head = nn.Linear(d, 1)
            nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)

        def forward(s, z, q=None):
            h = z if s.tcn is None else torch.cat([z, s.tcn(q)], 1)
            return (s.lin(z) + s.head(s.body(h)))[:, 0]
    return Net()


class HARNet:
    """``fit(X, y, rv2, ...)`` with ``X = [x_lin (n_lin cols) | seq (n_seq cols)]``; ``predict(X)`` -> log-vol."""

    def __init__(self, n_lin: int, **params):
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'unknown HARNet params {sorted(unknown)}')
        self.cfg = dict(DEFAULTS, **params); self.n_lin = int(n_lin)
        self.state = None; self.info = {}

    # --------------------------------------------------------------------------------------------- helpers
    def _device(self):
        import torch
        d = self.cfg['device']
        return torch.device(d) if d else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _split(self, X):
        X = np.asarray(X, np.float64)
        return X[:, :self.n_lin], X[:, self.n_lin:self.n_lin + int(self.cfg['n_seq'])]

    def _z(self, X):
        xl, xs = self._split(X)
        z = (np.nan_to_num(xl) - self.mu) / self.sd
        q = (np.nan_to_num(xs, nan=self.qmu) - self.qmu) / self.qsd if xs.shape[1] else None
        return z.astype(np.float32), (None if q is None else q.astype(np.float32))

    # --------------------------------------------------------------------------------------------- fit
    def fit(self, X, y, rv2, Xv=None, yv=None, rv2v=None, off=None, scl=None, offv=None, sclv=None) -> 'HARNet':
        """y = target log-vol, rv2 = target variance (for QLIKE). off/scl: per-row affine map of the net output
        (default 0/1). Validation arrays (``Xv`` ...) drive early stopping; without them the last 15% of the
        (time-ordered) training rows are held out."""
        import torch
        from sklearn.linear_model import LinearRegression
        c = self.cfg
        y = np.asarray(y, float); rv2 = np.asarray(rv2, float)
        off = np.zeros_like(y) if off is None else np.asarray(off, float)
        scl = np.ones_like(y) if scl is None else np.asarray(scl, float)
        if Xv is None:
            k = int(len(y) * 0.85)
            Xv, yv, rv2v, offv, sclv = X[k:], y[k:], rv2[k:], off[k:], scl[k:]
            X, y, rv2, off, scl = X[:k], y[:k], rv2[:k], off[:k], scl[:k]
        offv = np.zeros(len(yv)) if offv is None else np.asarray(offv, float)
        sclv = np.ones(len(yv)) if sclv is None else np.asarray(sclv, float)
        m = np.isfinite(y) & np.isfinite(rv2); mv = np.isfinite(yv) & np.isfinite(rv2v)
        X, y, rv2, off, scl = np.asarray(X)[m], y[m], rv2[m], off[m], scl[m]
        Xv, yv, rv2v, offv, sclv = np.asarray(Xv)[mv], np.asarray(yv)[mv], np.asarray(rv2v)[mv], offv[mv], sclv[mv]
        if c['max_rows'] and len(y) > c['max_rows']:     # optional subsample for very large pooled sets
            sel = np.sort(np.random.default_rng(c['seed']).choice(len(y), c['max_rows'], replace=False))
            X, y, rv2, off, scl = X[sel], y[sel], rv2[sel], off[sel], scl[sel]
        xl, xs = self._split(X)
        xl = np.nan_to_num(xl)
        self.mu = xl.mean(0); self.sd = xl.std(0); self.sd[self.sd < 1e-12] = 1.0
        self.qmu = float(np.nanmean(xs)) if xs.shape[1] else 0.0
        self.qsd = float(np.nanstd(xs)) + 1e-12 if xs.shape[1] else 1.0
        # OLS on the (normalised) target -> exact HAR / HAR-X fit, then re-parametrised on z = (x - mu) / sd
        ols = LinearRegression().fit(xl, (y - off) / scl)
        self.ols_coef, self.ols_intercept = ols.coef_.copy(), float(ols.intercept_)
        torch.manual_seed(int(c['seed'])); np.random.seed(int(c['seed']))
        dev = self._device()
        net = _build(self.n_lin, int(c['n_seq']), c).to(dev)
        with torch.no_grad():
            net.lin.weight.copy_(torch.as_tensor((self.ols_coef * self.sd)[None], dtype=torch.float32))
            net.lin.bias.fill_(float(self.ols_intercept + self.ols_coef @ self.mu))
        if not c['train_linear']:
            net.lin.requires_grad_(False)
        T = lambda a: None if a is None else torch.as_tensor(a, dtype=torch.float32, device=dev)
        z, q = self._z(X); zv, qv = self._z(Xv)
        Z, Q, Y, L2, O, S = T(z), T(q), T(y), T(np.log(rv2 + EPS)), T(off), T(scl)
        Zv, Qv, Ov, Sv = T(zv), T(qv), T(offv), T(sclv)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=c['lr'],
                                weight_decay=c['weight_decay'])

        def val_loss():
            p = self._forward(net, Zv, Qv, Ov, Sv)
            sm = c['stop_metric'] or c['loss']
            return qlike(rv2v, p) if sm == 'qlike' else float(np.mean((p - yv) ** 2))
        best = val_loss(); self.info = {'val_step0': best, 'val_hist': [], 'best_epoch': -1}
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        bad, n, bs = 0, len(y), int(c['batch_size'])
        g = torch.Generator(device='cpu').manual_seed(int(c['seed']))
        for ep in range(int(c['epochs'])):
            net.train()
            perm = torch.randperm(n, generator=g).to(dev)
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                out = net(Z[b], None if Q is None else Q[b])
                loss = _torch_loss(c['loss'], O[b] + S[b] * out, Y[b], L2[b])
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            vl = val_loss(); self.info['val_hist'].append(vl)
            if vl < best - 1e-6:
                best, bad, self.info['best_epoch'] = vl, 0, ep
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= int(c['patience']):
                    break
        net.load_state_dict(best_state)
        self.info['val_best'] = best
        self.state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        self._net = None
        return self

    @staticmethod
    def _forward(net, Z, Q, O, S, bs=65536):
        import torch
        net.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(Z), bs):
                outs.append(net(Z[i:i + bs], None if Q is None else Q[i:i + bs]))
        out = torch.cat(outs) if outs else torch.zeros(0, device=Z.device)
        return (O + S * out).double().cpu().numpy()

    # --------------------------------------------------------------------------------------------- predict
    def _get_net(self):
        import torch
        if getattr(self, '_net', None) is None:
            net = _build(self.n_lin, int(self.cfg['n_seq']), self.cfg)
            net.load_state_dict({k: torch.as_tensor(v) for k, v in self.state.items()})
            self._net = net.to(torch.device('cpu'))
        return self._net

    def predict(self, X, off=None, scl=None) -> np.ndarray:
        """log-vol forecast per row (CPU, float32 net). Rows with any NaN HAR lag stay NaN-free (nan -> 0 like
        the OLS models); callers mask warm-up rows."""
        import torch
        z, q = self._z(X)
        n = len(z)
        O = torch.as_tensor(np.zeros(n) if off is None else off, dtype=torch.float32)
        S = torch.as_tensor(np.ones(n) if scl is None else scl, dtype=torch.float32)
        return self._forward(self._get_net(), torch.as_tensor(z), None if q is None else torch.as_tensor(q), O, S)

    def predict_ols(self, X, off=None, scl=None) -> np.ndarray:
        """The OLS (step-0) forecast in float64."""
        xl, _ = self._split(X)
        p = np.nan_to_num(xl) @ self.ols_coef + self.ols_intercept
        return (0.0 if off is None else off) + (1.0 if scl is None else scl) * p

    # --------------------------------------------------------------------------------------------- persistence
    def to_state(self) -> dict:
        return {'__harnet__': 1, 'n_lin': self.n_lin, 'cfg': {k: v for k, v in self.cfg.items() if k != 'device'},
                'mu': self.mu, 'sd': self.sd, 'qmu': self.qmu, 'qsd': self.qsd, 'ols_coef': self.ols_coef,
                'ols_intercept': self.ols_intercept, 'state': self.state, 'info': self.info}

    @classmethod
    def from_state(cls, d: dict) -> 'HARNet':
        self = cls(d['n_lin'], **d['cfg'])
        for k in ('mu', 'sd', 'qmu', 'qsd', 'ols_coef', 'ols_intercept', 'state', 'info'):
            setattr(self, k, d[k])
        self._net = None
        return self

    def __getstate__(self):
        d = dict(self.__dict__); d['_net'] = None
        return d


def harnet_init_check(model: HARNet, X) -> float:
    """max |net(step 0) - OLS| -- only meaningful on a model built with ``epochs=0``."""
    return float(np.max(np.abs(model.predict(X) - model.predict_ols(X))))
