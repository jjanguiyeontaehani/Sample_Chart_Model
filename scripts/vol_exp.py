"""Volatility / regime / direction experiments on the Alpaca 1h series (AAPL, GOOGL, QQQ, TQQQ).

Self-contained (does not use model/train.py): own causal feature set, targets, baselines, HGB and a small
Transformer over the last W bars. Expanding walk-forward folds on the common bar grid (same rule as
``train.walk_forward_length``: fold f keeps n*(1-(F-1-f)*0.15) bars, split 70/15/15); samples whose
target window crosses a split end are purged. Model selection = early stopping on val; test is reported.

Targets (per offset h in --offsets):
  vol : y_h = log sqrt(sum_{i=1..h} r_{t+i}^2)  (future realized vol, log)
        regime = per-symbol tercile of y_h (train thresholds); barrier-any = max_i |log c_{t+i}/c_t| > K*sigma_t*sqrt(h)
  dir : 1[log c_{t+h}/c_t > 0]

    python scripts/vol_exp.py --task vol --feats base --models baselines hgb tf --seeds 0 1 2
    python scripts/vol_exp.py --task vol --feats exog --models hgb tf harx
    python scripts/vol_exp.py --task dir --feats base|exog --models hgb tf
Results append to runs/vol/results.jsonl; predictions to runs/vol/preds/*.npz.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'model'))
from data.exog import build_exog  # noqa: E402

SYMS = ['AAPL', 'GOOGL', 'QQQ', 'TQQQ']
WARM = 300
K_BAR = 1.5
EPS = 1e-8


# --------------------------------------------------------------------------------------------- data
def roll_sum(x, w):
    c = np.cumsum(np.r_[0.0, x]); o = np.full(len(x), np.nan); o[w - 1:] = c[w:] - c[:-w]; return o


def ewm_var(r2, hl):
    return pd.Series(r2).ewm(halflife=hl, adjust=False).mean().values


def load(sym, data_dir):
    f = sorted(glob.glob(os.path.join(data_dir, f'{sym}_1h_alpaca_*.csv')))[-1]
    df = pd.read_csv(f, usecols=['Date', 'open', 'high', 'low', 'close', 'volume'])
    df['Date'] = pd.to_datetime(df['Date'])
    return df


def base_features(df):
    c = df['close'].values.astype(float); lc = np.log(c)
    r = np.r_[0.0, np.diff(lc)]
    ny = df['Date'].dt.tz_localize('UTC').dt.tz_convert('America/New_York')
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
    # same-tod realized |r| over the last 5 days (intraday seasonality, causal)
    F['tod_absr5'] = pd.Series(np.abs(r)).groupby(tod).transform(lambda s: s.shift(0).rolling(5).mean()).values
    F['tod_absr5'] = np.log(F['tod_absr5'] + 1e-5)
    return pd.DataFrame(F), r, lc, day


def targets(r, lc, offs, sig):
    n = len(r); Y = np.full((n, len(offs)), np.nan); B = np.full((n, len(offs)), np.nan); D = np.full((n, len(offs)), np.nan)
    RV2 = np.full((n, len(offs)), np.nan)
    c2 = np.cumsum(np.r_[0.0, r ** 2])
    for j, h in enumerate(offs):
        t = np.arange(n - h)
        rv2 = c2[t + 1 + h] - c2[t + 1]
        RV2[t, j] = rv2; Y[t, j] = 0.5 * np.log(rv2 + EPS)
        D[t, j] = (lc[t + h] - lc[t] > 0).astype(float)
        mx = np.max(np.abs(np.stack([lc[t + i] - lc[t] for i in range(1, h + 1)], 1)), 1)
        B[t, j] = (mx > K_BAR * sig[t] * np.sqrt(h)).astype(float)
    return Y, RV2, B, D


def fold_bounds(n, fold, nf, ratios=(0.7, 0.15, 0.15)):
    L = int(round(n * (1.0 - (nf - 1 - fold) * ratios[2] / sum(ratios))))
    a = int(L * ratios[0] / sum(ratios)); b = int(L * (ratios[0] + ratios[1]) / sum(ratios))
    return a, b, L


# ------------------------------------------------------------------------------------------- models
class TF:
    """Small Transformer head over the last W bars (readout = last token).

    Generalization options (defaults = the original model, bit-identical):
      share=True, loops=k : weight-tied looped depth; the ``layers`` unique layers are applied k times in order
                            (param count of ``layers`` layers, depth ``layers*k``).
      ff (FFN width multiple of d, default 2), attn_drop (attention-weight dropout; default = drop).
      init_scale=alpha, head_zero, res_scale : opt-in init rescaling after the default init
                            (``model/init_scale.rescale_init``: all >=2-D weights except pos x alpha; zero output head;
                            residual out-projections x 1/sqrt(2 * n_layers)).
    ``fit`` options: opt='muon' (torch.optim.Muon on the 2D hidden matrices qkv/out/FFN, AdamW for the rest), wd,
    ema (EMA-of-weights decay; val, early stopping and predictions use the EMA weights), noise (train-only Gaussian
    input noise, sigma in train-std units, symbol dummies excluded), crop (min context fraction: each train batch
    sees the last L~U[crop*W, W] bars, eval at W), symdrop (train-only probability of zeroing a sample's symbol
    dummies), eval_every (val evaluations per epoch; patience counts evaluations; with grad_accum, evaluations sit on
    optimizer-step boundaries, at most one per step), grad_accum (1 = step every batch; integer K = accumulate K
    batches then step; 'epoch' = accumulate the whole epoch and step once. Each batch loss is weighted by its share
    of the group's samples, so the accumulated gradient equals the group's full-batch mean gradient; grad clipping,
    EMA and the LR schedule act per optimizer step), sched ('const' | 'cosine': per-step linear warmup over
    ``warmup`` x planned steps, then cosine to ``min_lr_ratio`` x lr at epochs x steps_per_epoch)."""

    def __init__(self, nin, nout, task, W=64, d=64, layers=2, heads=4, drop=0.1, seed=0, dev='cuda',
                 share=False, loops=1, init_scale=1.0, head_zero=False, res_scale=False, ff=2, attn_drop=None):
        import torch, torch.nn as nn
        torch.manual_seed(seed); np.random.seed(seed)
        self.torch, self.dev, self.W, self.task, self.seed = torch, dev, W, task, seed

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.inp = nn.Linear(nin, d); s.pos = nn.Parameter(torch.zeros(1, W, d))
                mk = lambda: nn.TransformerEncoderLayer(d, heads, ff * d, drop, batch_first=True, norm_first=True)
                el = mk()
                if share:
                    s.blocks = nn.ModuleList([el] + [mk() for _ in range(layers - 1)]); s.loops = loops
                else:
                    s.enc = nn.TransformerEncoder(el, layers)
                s.norm = nn.LayerNorm(d); s.head = nn.Linear(d, nout)
                s.drop = nn.Dropout(drop)

            def forward(s, x):
                h = s.drop(s.inp(x) + s.pos[:, s.pos.shape[1] - x.shape[1]:])
                if share:
                    for _ in range(s.loops):
                        for b in s.blocks:
                            h = b(h)
                else:
                    h = s.enc(h)
                return s.head(s.norm(h[:, -1]))
        self.net = Net()
        if attn_drop is not None:   # opt-in: attention-weight dropout separate from the residual/FFN dropout
            for m in self.net.modules():
                if isinstance(m, nn.MultiheadAttention):
                    m.dropout = float(attn_drop)
        if init_scale != 1.0 or head_zero or res_scale:   # opt-in (model/init_scale.py); defaults untouched
            from init_scale import rescale_init
            rescale_init(self.net, init_scale, head_zero, res_scale)
        self.net = self.net.to(dev)
        self.pnet = self.net   # network used for val/predict (the EMA copy when fit(ema=...))

    def _batches(self, X, idx, bs, shuffle):
        torch = self.torch
        if not isinstance(X, torch.Tensor):   # WindowGather / Materialized: idx = device window starts
            yield from self._device_batches(X, idx, bs, shuffle); return
        o = np.random.permutation(len(idx)) if shuffle else np.arange(len(idx))
        ar = torch.arange(-self.W + 1, 1, device=self.dev)
        for i in range(0, len(o), bs):
            sel = idx[o[i:i + bs]]
            s = torch.as_tensor(sel[:, 0], device=self.dev); t = torch.as_tensor(sel[:, 1], device=self.dev)
            yield o[i:i + bs], X[s[:, None], t[:, None] + ar[None]]

    def _device_batches(self, X, idx, bs, shuffle):
        """Device-index batches (``--loader gather|materialize``). Order: the same numpy permutation as the index
        path uploaded once per epoch (``shuffle_mode='numpy'``, bit-identical batches) or ``torch.randperm`` on the
        device from a seeded generator (``'device'``)."""
        torch = self.torch; n = int(idx.shape[0])
        order = None
        if shuffle:
            if getattr(self, 'shuffle_mode', 'numpy') == 'device':
                if getattr(self, '_gen', None) is None:
                    self._gen = torch.Generator(device=self.dev); self._gen.manual_seed(self.seed)
                order = torch.randperm(n, generator=self._gen, device=self.dev)
            else:
                order = torch.as_tensor(np.random.permutation(n), device=self.dev)
        for pos, xb, _ in X.batches(idx, bs, order):
            yield pos, xb

    def param_groups(self):
        """(muon, adamw) parameter lists. Muon = 2D weight matrices inside the encoder blocks (stacked qkv
        in_proj, out_proj, FFN linear1/linear2); AdamW = input projection (embedding), pos, head, norms, biases."""
        mu, rest = [], []
        for n, p in self.net.named_parameters():
            (mu if p.ndim == 2 and n.startswith(('enc.', 'blocks.')) else rest).append(p)
        return mu, rest

    def _optimizers(self, opt, lr, wd, muon_lr, betas=(0.9, 0.999), eps=1e-8):
        torch = self.torch
        if opt == 'adamw':
            return [torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=wd, betas=betas, eps=eps)]
        mu, rest = self.param_groups()
        if hasattr(torch.optim, 'Muon'):
            muon = torch.optim.Muon(mu, lr=muon_lr, weight_decay=wd, momentum=0.95, nesterov=True, ns_steps=5,
                                    adjust_lr_fn='match_rms_adamw')
        else:
            raise RuntimeError('torch.optim.Muon not available (needs torch >= 2.9)')
        return [muon, torch.optim.AdamW(rest, lr=lr, weight_decay=wd, betas=betas, eps=eps)]

    def fit(self, X, idx_tr, y_tr, idx_va, y_va, epochs=30, patience=4, lr=5e-4, bs=512, wd=0.05, opt='adamw',
            muon_lr=None, ema=0.0, noise=0.0, crop=1.0, symdrop=0.0, sym_cols=None, eval_every=1,
            grad_accum=1, sched='const', warmup=0.0, min_lr_ratio=0.0, betas=(0.9, 0.999), eps=1e-8, clip=1.0,
            loss='mse', huber_delta=1.0, qlike_scale=None):
        """... loss (vol): 'mse' (default) | 'huber' (delta ``huber_delta``) | 'qlike' on the standardised log-vol
        targets: d = 2 * s * (y - p) with s = ``qlike_scale`` (per-output target std) -> exp(d) - d - 1, i.e. QLIKE of
        the implied variance forecast. Early stopping uses the same loss on val. clip: grad-norm clip (<= 0: off)."""
        torch = self.torch; F = torch.nn.functional
        opts = self._optimizers(opt, lr, wd, lr if muon_lr is None else muon_lr, tuple(betas), eps)
        self.loss = loss; self.huber_delta = huber_delta
        self.qlike_scale = None if qlike_scale is None else np.asarray(qlike_scale, np.float32)
        qs = None if qlike_scale is None else torch.as_tensor(self.qlike_scale, device=self.dev)
        ytr = torch.as_tensor(y_tr, dtype=torch.float32, device=self.dev)
        best, bad, state, hist = np.inf, 0, None, []
        self.train_secs, self.epoch_secs, self.train_loss = [], [], []
        cuda = str(self.dev).startswith('cuda')
        if ema:
            from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
            self.pnet = AveragedModel(self.net, multi_avg_fn=get_ema_multi_avg_fn(ema), use_buffers=True)
        aug = noise > 0 or crop < 1 or symdrop > 0
        if aug:   # own generator: augmentation draws do not shift the dropout / init RNG streams
            g = torch.Generator(device=self.dev); g.manual_seed(10_000 + self.seed)
            sc = torch.zeros(self.net.inp.in_features, dtype=torch.bool, device=self.dev)
            if sym_cols is not None and len(sym_cols):
                sc[torch.as_tensor(np.asarray(sym_cols), device=self.dev)] = True
            Lmin = min(self.W, max(2, int(round(crop * self.W))))
        nb_ep = -(-len(idx_tr) // bs)
        K = nb_ep if grad_accum == 'epoch' else max(1, min(int(grad_accum), nb_ep))   # batches per optimizer step
        S = -(-nb_ep // K); k = max(1, min(int(eval_every), S))                       # optimizer steps per epoch
        step_end = lambda s_: min(s_ * K, nb_ep)                                        # batch count closing step s_
        at = {step_end(int(round(S * j / k))) for j in range(1, k + 1)}   # batch counts after which val is evaluated
        n_tr = len(idx_tr)
        bsz = lambda b: min(bs, n_tr - b * bs)                                          # size of batch b (0-based)
        # sample-weighted share of each batch in its step: loss_b * n_b / n_group  ->  grad = full-group mean grad
        wb = np.empty(nb_ep)
        for g0 in range(0, nb_ep, K):
            gs = range(g0, min(g0 + K, nb_ep)); ng = sum(bsz(b) for b in gs)
            for b in gs:
                wb[b] = bsz(b) / ng
        self.grad_accum, self.steps_per_epoch = grad_accum, S
        scheds = []
        if sched != 'const':
            import math
            total = max(1, int(epochs) * S); wu = int(round(float(warmup) * total))

            def mult(st):   # linear warmup then cosine to min_lr_ratio, per optimizer step
                if wu > 0 and st < wu:
                    return (st + 1) / wu
                pr = min(max((st - wu) / max(1, total - wu), 0.0), 1.0)
                if sched == 'linear':
                    return min_lr_ratio + (1 - min_lr_ratio) * (1 - pr)
                return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * pr)) if sched == 'cosine' else 1.0
            scheds = [torch.optim.lr_scheduler.LambdaLR(op, mult) for op in opts]
        self.lr_hist = []; nstep = 0; self.best_step = 0
        self.evals_per_epoch = len(at); stop = False
        for ep in range(epochs):
            if cuda: torch.cuda.synchronize()
            t0 = time.perf_counter(); lsum = torch.zeros((), device=self.dev); nb = 0; tval = 0.0
            self.net.train()
            for o, xb in self._batches(X, idx_tr, bs, True):
                if aug:
                    xb = xb.float()
                    if crop < 1:
                        L = int(torch.randint(Lmin, self.W + 1, (1,), generator=g, device=self.dev))
                        xb = xb[:, self.W - L:]
                    if noise > 0:
                        xb = xb + noise * torch.randn(xb.shape, generator=g, device=self.dev) * (~sc)
                    if symdrop > 0:
                        drop_s = torch.rand(xb.shape[0], 1, 1, generator=g, device=self.dev) < symdrop
                        xb = xb.masked_fill(drop_s & sc, 0.0)
                out = self.net(xb); yb = ytr[torch.as_tensor(o, device=self.dev)]
                m = ~torch.isnan(yb)
                if self.task != 'vol':
                    loss = F.binary_cross_entropy_with_logits(out[m], yb[m])
                elif self.loss == 'mse':
                    loss = F.mse_loss(out[m], yb[m])
                elif self.loss == 'huber':
                    loss = F.huber_loss(out[m], yb[m], delta=self.huber_delta)
                else:   # qlike on the implied variance (per-output scale broadcast over the batch)
                    dq = (2 * qs * (yb - out.float()))[m].clamp(max=20.0)
                    loss = (torch.exp(dq) - dq - 1).mean()
                if nb % K == 0:
                    for op in opts:
                        op.zero_grad()
                (loss if K == 1 else loss * float(wb[nb])).backward()
                lsum += loss.detach(); nb += 1
                if nb % K and nb != nb_ep:
                    continue   # accumulate: no step yet
                if clip and clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), clip)
                for op in opts:
                    op.step()
                for sc_ in scheds:
                    sc_.step()
                nstep += 1
                if scheds:
                    self.lr_hist.append(opts[-1].param_groups[0]['lr'])
                if ema:
                    self.pnet.update_parameters(self.net)
                if nb in at:
                    if cuda: torch.cuda.synchronize()
                    t1 = time.perf_counter(); vl = self._val_loss(X, idx_va, y_va); hist.append(vl)
                    if vl < best - 1e-5:
                        best, bad = vl, 0; self.best_ep = ep; self.best_eval = len(hist); self.best_step = nstep
                        state = {k_: v.detach().clone() for k_, v in self.pnet.state_dict().items()}
                    else:
                        bad += 1
                    self.net.train(); tval += time.perf_counter() - t1
                    if bad >= patience:
                        stop = True; break
            if cuda: torch.cuda.synchronize()
            el = time.perf_counter() - t0
            self.train_secs.append(el - tval); self.train_loss.append(float(lsum) / max(nb, 1)); self.epoch_secs.append(el)
            if stop:
                break
        self.pnet.load_state_dict(state); self.hist = hist; self.n_steps = nstep
        self.best_epoch_frac = self.best_eval / self.evals_per_epoch   # epochs of training at the selected weights
        return self

    def _val_loss(self, X, idx_va, yv):
        pv = self.predict(X, idx_va, raw=True)
        m = ~np.isnan(yv)
        if self.task == 'vol':
            lf = getattr(self, 'loss', 'mse')
            if lf == 'huber':
                e = np.abs(pv[m] - yv[m]); dl = self.huber_delta
                return np.mean(np.where(e < dl, 0.5 * e ** 2, dl * (e - 0.5 * dl)))
            if lf == 'qlike':
                dq = np.minimum((2 * self.qlike_scale[None] * (yv - pv))[m], 20.0)
                return np.mean(np.exp(dq) - dq - 1)
            return np.mean((pv[m] - yv[m]) ** 2)
        p = 1 / (1 + np.exp(-pv[m])); return -np.mean(yv[m] * np.log(p + 1e-7) + (1 - yv[m]) * np.log(1 - p + 1e-7))

    def predict(self, X, idx, raw=False):
        torch = self.torch; net = self.pnet; net.eval()
        out = np.zeros((len(idx), self.net.head.out_features), np.float32)
        with torch.no_grad():
            for o, xb in self._batches(X, idx, 4096, False):
                out[o.cpu().numpy() if isinstance(o, torch.Tensor) else o] = net(xb).float().cpu().numpy()
        return out


def garch_preds(r, tr_end, offs):
    from arch import arch_model
    x = r * 100
    res = arch_model(x[1:tr_end], mean='Zero', vol='GARCH', p=1, q=1, dist='normal', rescale=False).fit(disp='off')
    am = arch_model(x[1:], mean='Zero', vol='GARCH', p=1, q=1, dist='normal', rescale=False)
    f = am.fix(res.params).forecast(horizon=max(offs), start=0, reindex=False).variance.values  # row i -> origin x[1+i]
    cv = np.cumsum(f, 1)
    out = np.full((len(r), len(offs)), np.nan)
    for j, h in enumerate(offs):
        out[1:, j] = 0.5 * np.log(cv[:, h - 1] / 1e4 + EPS)
    return out


# ------------------------------------------------------------------------------------------- metrics
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    m = ~np.isnan(y) & ~np.isnan(s)
    return float(roc_auc_score(y[m], s[m])) if m.sum() > 10 and len(np.unique(y[m])) == 2 else np.nan


def vol_metrics(P, S, offs, sp='test'):
    """P[sp]: (N, H) predicted log vol; S[sp] dict with Y, RV2, B, sym, sig, thr (per-sym train terciles)."""
    from scipy.stats import spearmanr
    from sklearn.metrics import f1_score
    out = {}
    for j, h in enumerate(offs):
        y = S[sp]['Y'][:, j]; p = P[sp][:, j]; m = ~np.isnan(y) & ~np.isnan(p)
        c = np.nanmean(S['val']['RV2'][:, j] / np.exp(2 * P['val'][:, j]))  # val-calibrated variance scale
        f2 = c * np.exp(2 * p[m]); rv2 = S[sp]['RV2'][m, j] + EPS
        ql = np.mean(rv2 / f2 - np.log(rv2 / f2) - 1)
        ics = []
        ytrue_c = np.zeros(m.sum(), int); ypred_c = np.zeros(m.sum(), int)
        sy = S[sp]['sym'][m]
        for k in np.unique(sy):
            q = sy == k
            ics.append(spearmanr(y[m][q], p[m][q]).statistic)
            lo, hi = S['thr'][k][j]
            ytrue_c[q] = np.digitize(y[m][q], [lo, hi])
            pv = P['val'][:, j][S['val']['sym'] == k]
            plo, phi = np.nanquantile(pv, [1 / 3, 2 / 3])
            ypred_c[q] = np.digitize(p[m][q], [plo, phi])
        bscore = p - np.log(S[sp]['sig'] * np.sqrt(h) + 1e-12)
        out[h] = {'mse': float(np.mean((y[m] - p[m]) ** 2)), 'qlike': float(ql), 'ic': float(np.mean(ics)),
                  'regF1': float(f1_score(ytrue_c, ypred_c, average='macro')), 'barAUC': auc(S[sp]['B'][:, j], bscore)}
    return out


def dir_metrics(P, S, offs, sp='test'):
    out = {}
    for j, h in enumerate(offs):
        y = S[sp]['D'][:, j]; p = P[sp][:, j]; m = ~np.isnan(y)
        up = float(np.mean(y[m]))
        acc = float(np.mean((p[m] > 0.5) == (y[m] > 0.5)))
        out[h] = {'auc': auc(y, p), 'acc': acc, 'up_rate': up, 'acc_minus_maj': acc - max(up, 1 - up)}
    return out


# ------------------------------------------------------------------------------------------ strategy
def daily_strategy(S, pred_vol7, prob7=None, sp='test', cap=1.5, cost_bps=5.0):
    """Daily rebalance at each day's last bar. vol: w = min(cap, median_val(pv)/pv); dir: w = 1[p>0.5]."""
    res = {}
    for k in np.unique(S[sp]['sym']):
        q = (S[sp]['sym'] == k) & (S[sp]['last'] > 0)
        lc = S[sp]['lc'][q]
        R = np.r_[np.exp(np.diff(lc)) - 1, np.nan][:-1]  # return from this day's close to next day's close
        if prob7 is None:
            pv = np.exp(pred_vol7[sp][q])
            qv = (S['val']['sym'] == k) & (S['val']['last'] > 0)
            ref = np.nanmedian(np.exp(pred_vol7['val'][qv]))
            w = np.minimum(cap, ref / pv)[:-1]
        else:
            w = (prob7[sp][q] > 0.5).astype(float)[:-1]
        tc = cost_bps * 1e-4 * np.abs(np.diff(np.r_[1.0 if prob7 is None else 0.0, w]))
        ret = w * R - tc
        res[k] = {'strat': ret, 'bh': R, 'w': w}
    return res


def perf(ret):
    eq = np.cumprod(1 + ret); dd = 1 - eq / np.maximum.accumulate(eq)
    return {'sharpe': float(np.mean(ret) / (np.std(ret) + 1e-12) * np.sqrt(252)), 'mdd': float(dd.max()),
            'tot': float(eq[-1] - 1)}


def summarize_strategy(res):
    out = {}
    for k, v in res.items():
        a, b = perf(v['strat']), perf(v['bh'])
        out[SYMS[int(k)]] = {'sh': a['sharpe'], 'sh_bh': b['sharpe'], 'mdd': a['mdd'], 'mdd_bh': b['mdd'], 'tot': a['tot'], 'tot_bh': b['tot'],
                  'expo': float(np.mean(v['w'])), 'turn_yr': float(np.mean(np.abs(np.diff(v['w']))) * 252)}
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data', 'alpaca'))
    ap.add_argument('--task', choices=['vol', 'dir'], default='vol')
    ap.add_argument('--feats', choices=['base', 'exog'], default='base')
    ap.add_argument('--models', nargs='+', default=['baselines', 'hgb', 'tf'])
    ap.add_argument('--offsets', nargs='+', type=int, default=[1, 7, 14, 30])
    ap.add_argument('--folds', type=int, default=3)
    ap.add_argument('--only-folds', nargs='*', type=int, default=None)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--window', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--dim', type=int, default=64)
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--tag', default='')
    ap.add_argument('--loader', choices=['index', 'gather', 'materialize'], default='index',
                    help='tf windows: index = (sym, t) host index -> device gather per batch (default); gather = '
                         'model/window_gather.WindowGather (device starts, flat base); materialize = every window '
                         'copied once to the device (benchmark only)')
    ap.add_argument('--gather-dtype', choices=['fp32', 'bf16'], default='fp32')
    ap.add_argument('--shuffle', choices=['numpy', 'device'], default='numpy',
                    help='gather/materialize epoch order: numpy permutation (= index path) or device randperm')
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--grad-accum', default='1', help='batches per optimizer step: 1 | K | "epoch"')
    ap.add_argument('--sched', choices=['const', 'cosine'], default='const', help='per-step LR schedule')
    ap.add_argument('--warmup', type=float, default=0.0, help='warmup fraction of planned optimizer steps')
    ap.add_argument('--out', default=os.path.join(ROOT, 'runs', 'vol'))
    a = ap.parse_args()
    offs = a.offsets; H = max(offs)
    os.makedirs(os.path.join(a.out, 'preds'), exist_ok=True)

    per = {}
    for i, s in enumerate(SYMS):
        df = load(s, a.data_dir)
        Fb, r, lc, day = base_features(df)
        sig = np.exp(Fb['ewm35'].values)
        Y, RV2, B, D = targets(r, lc, offs, sig)
        if a.feats == 'exog':
            Fe = build_exog(df['Date'], s, df['close'].values)
            Fb = pd.concat([Fb, Fe], axis=1)
        oh = np.zeros((len(df), len(SYMS))); oh[:, i] = 1
        Fb = pd.concat([Fb, pd.DataFrame(oh, columns=[f'sym_{x}' for x in SYMS])], axis=1)
        per[s] = dict(F=Fb, r=r, lc=lc, Y=Y, RV2=RV2, B=B, D=D, sig=sig, last=Fb['last'].values, n=len(df))
    cols = list(per[SYMS[0]]['F'].columns)
    n = min(v['n'] for v in per.values())
    print(f'features={len(cols)} n={n}', flush=True)

    folds = a.only_folds if a.only_folds is not None else range(a.folds)
    for fold in folds:
        tr_end, va_end, L = fold_bounds(n, fold, a.folds)
        rng = {'train': (WARM, tr_end - H), 'val': (tr_end, va_end - H), 'test': (va_end, L - H)}
        S = {}
        for sp, (lo, hi) in rng.items():
            parts = []
            for i, s in enumerate(SYMS):
                t = np.arange(lo, hi); parts.append((i, t))
            idx = np.concatenate([np.stack([np.full(len(t), i), t], 1) for i, t in parts])
            g = lambda key: np.concatenate([per[SYMS[i]][key][t] for i, t in parts])
            S[sp] = dict(idx=idx, sym=idx[:, 0], Y=g('Y'), RV2=g('RV2'), B=g('B'), D=g('D'), sig=g('sig'), last=g('last'),
                         lc=g('lc'), X=np.concatenate([per[SYMS[i]]['F'].values[t] for i, t in parts]).astype(np.float32),
                         lrv={k: np.concatenate([per[SYMS[i]]['F'][f'lrv{k}'].values[t] for i, t in parts]) for k in (1, 7, 14, 30, 35, 147)},
                         ewm35=np.concatenate([per[SYMS[i]]['F']['ewm35'].values[t] for i, t in parts]))
        S['thr'] = {i: [np.nanquantile(S['train']['Y'][S['train']['sym'] == i, j], [1 / 3, 2 / 3]) for j in range(len(offs))]
                    for i in range(len(SYMS))}
        mu = np.nanmean(S['train']['X'], 0); sd = np.nanstd(S['train']['X'], 0) + 1e-6
        sd[[c.startswith('sym_') for c in cols]] = 1; mu[[c.startswith('sym_') for c in cols]] = 0

        def record(name, P, extra=None):
            rec = {'task': a.task, 'feats': a.feats, 'fold': fold, 'model': name, 'tag': a.tag}
            if a.task == 'vol':
                rec['val'] = vol_metrics(P, S, offs, 'val'); rec['test'] = vol_metrics(P, S, offs, 'test')
                j7 = offs.index(7)
                pv7 = {sp: P[sp][:, j7] for sp in ('val', 'test')}
                st = summarize_strategy(daily_strategy(S, pv7))
                rec['strategy_test_cap1'] = summarize_strategy(daily_strategy(S, pv7, cap=1.0))
            else:
                rec['val'] = dir_metrics(P, S, offs, 'val'); rec['test'] = dir_metrics(P, S, offs, 'test')
                j7 = offs.index(7)
                st = summarize_strategy(daily_strategy(S, None, {sp: P[sp][:, j7] for sp in ('val', 'test')}))
            rec['strategy_test'] = st
            if extra: rec.update(extra)
            with open(os.path.join(a.out, 'results.jsonl'), 'a') as f:
                f.write(json.dumps(rec, default=float) + '\n')
            np.savez_compressed(os.path.join(a.out, 'preds', f'{a.task}_{a.feats}_{name}_f{fold}{a.tag}.npz'),
                                val=P['val'], test=P['test'])
            v = rec['test']
            print(f"[f{fold}] {name:12s} " + ' '.join(f"h{h}:" + ','.join(f"{k}={x:.3f}" for k, x in v[h].items()) for h in offs)
                  + ' | sharpe ' + ' '.join(f"{k}:{x['sh']:.2f}/{x['sh_bh']:.2f}" for k, x in st.items()), flush=True)

        if a.task == 'vol' and 'baselines' in a.models:
            Pp = {sp: np.stack([S[sp]['lrv'][h] for h in offs], 1) for sp in ('val', 'test')}
            record('persist', Pp)
            Pe = {sp: np.stack([S[sp]['ewm35'] + 0.5 * np.log(h) for h in offs], 1) for sp in ('val', 'test')}
            record('ewma', Pe)
            from sklearn.linear_model import LinearRegression

            def lin(fn, name):
                P = {'val': [], 'test': []}
                for j in range(len(offs)):
                    m = ~np.isnan(S['train']['Y'][:, j])
                    lr = LinearRegression().fit(fn('train')[m], S['train']['Y'][m, j])
                    for sp in ('val', 'test'):
                        P[sp].append(lr.predict(fn(sp)))
                record(name, {sp: np.stack(P[sp], 1) for sp in P})
            sym_oh = lambda sp: np.eye(len(SYMS))[S[sp]['sym']]
            har = lambda sp: np.column_stack([S[sp]['lrv'][7], S[sp]['lrv'][35], S[sp]['lrv'][147], sym_oh(sp)])
            lin(har, 'har')
            ci = [cols.index(c) for c in ('tod', 'first', 'last')]
            har_tod = lambda sp: np.column_stack([har(sp), np.eye(8)[S[sp]['X'][:, ci[0]].astype(int).clip(0, 7)], S[sp]['X'][:, ci[1:]]])
            lin(har_tod, 'har_tod')
            # GARCH(1,1) per symbol, params fit on train only
            G = {sp: np.full((len(S[sp]['sym']), len(offs)), np.nan) for sp in ('val', 'test')}
            for i, s in enumerate(SYMS):
                g = garch_preds(per[s]['r'], tr_end, offs)
                for sp in ('val', 'test'):
                    q = S[sp]['sym'] == i; G[sp][q] = g[S[sp]['idx'][q, 1]]
            record('garch', G)
        if a.task == 'vol' and 'harx' in a.models and a.feats == 'exog':
            from sklearn.linear_model import LinearRegression
            xc = [cols.index(c) for c in ('lvix', 'vix_ts_9d', 'vix_ts_3m', 'SPY_lrv7', 'VIXY_lrv7', 'fomc_today', 'cpi_today', 'earn_today', 'earn_to_next')]
            ci = [cols.index(c) for c in ('tod', 'first', 'last')]
            fn = lambda sp: np.nan_to_num(np.column_stack([S[sp]['lrv'][7], S[sp]['lrv'][35], S[sp]['lrv'][147], np.eye(len(SYMS))[S[sp]['sym']],
                                                           np.eye(8)[S[sp]['X'][:, ci[0]].astype(int).clip(0, 7)], S[sp]['X'][:, ci[1:]], S[sp]['X'][:, xc]]))
            P = {'val': [], 'test': []}
            for j in range(len(offs)):
                m = ~np.isnan(S['train']['Y'][:, j])
                lr = LinearRegression().fit(fn('train')[m], S['train']['Y'][m, j])
                for sp in P: P[sp].append(lr.predict(fn(sp)))
            record('harx_tod', {sp: np.stack(P[sp], 1) for sp in P})

        ykey = 'Y' if a.task == 'vol' else 'D'
        if 'hgb' in a.models:
            from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
            P = {'val': [], 'test': []}; t0 = time.time()
            for j in range(len(offs)):
                y = S['train'][ykey][:, j]; m = ~np.isnan(y)
                kw = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
                mdl = (HistGradientBoostingRegressor(**kw) if a.task == 'vol' else HistGradientBoostingClassifier(**kw)).fit(S['train']['X'][m], y[m])
                for sp in P:
                    P[sp].append(mdl.predict(S[sp]['X']) if a.task == 'vol' else mdl.predict_proba(S[sp]['X'])[:, 1])
            record('hgb', {sp: np.stack(P[sp], 1) for sp in P}, {'secs': time.time() - t0})
        if 'tf' in a.models:
            import torch
            Xg = {}
            for i, s in enumerate(SYMS):
                Z = (per[s]['F'].values.astype(np.float32) - mu) / sd
                Xg[i] = np.nan_to_num(np.clip(Z, -8, 8))
            from window_gather import WindowGather, MaterializedWindows, peak_rss_mb
            Wn = a.window
            if a.loader == 'index':
                X = torch.as_tensor(np.stack([Xg[i][:n] for i in range(len(SYMS))]), device='cuda')
                src = lambda idx: idx
            else:
                G = WindowGather([Xg[i][:n] for i in range(len(SYMS))], Wn, 'cuda', a.gather_dtype)
                to_start = lambda idx: torch.as_tensor(G.offsets[idx[:, 0]] + idx[:, 1] - Wn + 1, device='cuda')
                if a.loader == 'gather':
                    X = G; src = to_start
                else:   # one materialized window tensor per index set (train / val / test concatenated)
                    cache = {}

                    def src(idx):
                        st = to_start(idx)
                        w = torch.cat([G.windows(st[i:i + 8192]) for i in range(0, len(st), 8192)])
                        cache.setdefault('w', []).append(w)
                        return w, len(st)
            ytr = S['train'][ykey]; ym = np.nanmean(ytr, 0) if a.task == 'vol' else np.zeros(len(offs)); ys = np.nanstd(ytr, 0) if a.task == 'vol' else np.ones(len(offs))
            idx_tr = S['train']['idx'].copy(); idx_tr = idx_tr[idx_tr[:, 1] >= a.window]
            ytr_n = (S['train'][ykey][S['train']['idx'][:, 1] >= a.window] - ym) / ys
            yva_n = (S['val'][ykey] - ym) / ys
            I = {'tr': idx_tr, 'val': S['val']['idx'], 'test': S['test']['idx']}
            if a.loader == 'materialize':
                parts = {k: src(v) for k, v in I.items()}; off = 0; I = {}
                for k, (w, nk) in parts.items():
                    I[k] = torch.arange(off, off + nk, device='cuda'); off += nk
                X = MaterializedWindows(torch.cat([w for w, _ in parts.values()])); del parts, cache
            else:
                I = {k: src(v) for k, v in I.items()}
            mem_b = X.numel() * X.element_size() if isinstance(X, torch.Tensor) else X.nbytes()
            for seed in a.seeds:
                t0 = time.time(); torch.cuda.reset_peak_memory_stats()
                m = TF(len(cols), len(offs), a.task, W=a.window, d=a.dim, layers=a.layers, drop=a.drop, seed=seed)
                m.shuffle_mode = a.shuffle
                m.fit(X, I['tr'], ytr_n, I['val'], yva_n, epochs=a.epochs, lr=a.lr, bs=a.bs, patience=a.patience,
                      grad_accum=a.grad_accum if a.grad_accum == 'epoch' else int(a.grad_accum), sched=a.sched,
                      warmup=a.warmup)
                P = {}
                for sp in ('val', 'test'):
                    o = m.predict(X, I[sp])
                    P[sp] = o * ys + ym if a.task == 'vol' else 1 / (1 + np.exp(-o))
                ntr = len(idx_tr)
                record(f'tf_s{seed}', P, {'best_ep': m.best_ep, 'val_hist': m.hist, 'secs': time.time() - t0,
                                          'loader': a.loader, 'train_loss': m.train_loss, 'train_secs': m.train_secs,
                                          'epoch_secs': m.epoch_secs,
                                          'samples_per_s': float(ntr * len(m.train_secs) / sum(m.train_secs)),
                                          'gpu_peak_mb': torch.cuda.max_memory_allocated() / 2 ** 20,
                                          'data_mb': mem_b / 2 ** 20, 'cpu_peak_mb': peak_rss_mb()})


if __name__ == '__main__':
    main()
