"""Grokking experiment (Power et al. 2022): does a tiny Transformer trained for very many full-batch steps with strong
weight decay show delayed generalization (val improves long after train loss has collapsed)?

    python scripts/grokking.py modadd --frac 0.3 --wd 1.0 --steps 100000 --name ma_f30_wd1     # control
    python scripts/grokking.py stock --target vol --set s4 --wd 1.0 --steps 100000 --name vol_s4_wd1
    python scripts/grokking.py stock --target vol --set s4 --wd 1.0 --steps 300000 --ckpt-every 10000 --name vol_s4_wd1_ck --resume vol_s4_wd1_ck
    python scripts/grokking.py report                                                         # runs/grok/report_auto.md + PNGs
    python scripts/grokking.py compare vol_s4_wd1 sig_s4_wd1                                  # step-4 test comparison

modadd: (a + b) mod p, inputs [a, b, '='], train on a random ``frac`` of all p^2 pairs, readout at '='.
stock : the pooled hourly features (``runs/pooled/cache/feats_64_0_earnown.pkl``, the 64-symbol run's features) over the
        last W bars, one sample per symbol per trading day (the day's last bar), fold ``--fold`` of the walk-forward
        split (``pooled_exp.fold_bounds``). Train t in [tr - years, tr - h) (purged), val t in [tr, va - h),
        test t in [va, L - h). Targets: ``vol`` = log-RV over the next h=7 bars (``risk.future_logvol``, standardised
        with the train mean/std, MSE), ``sig`` = vol-scaled triple barrier (k=0.5, h=7, per-symbol train sigma,
        ``pooled.barrier_labels``; 3 classes, cross entropy), ``ret`` = future log return log(close[t+h]/close[t])
        (h = --ret-h, default 7; divided by the train std, no centring, MSE; metrics: skill vs the zero forecast and
        direction accuracy). The purge gap is the target horizon. Feature scaling = train-row mean/std, clip +-8,
        NaN -> 0.
Training: AdamW (betas 0.9/0.98), lr with linear warmup then constant, no dropout, no early stopping. Val is evaluated
at log-spaced steps; test only at the best-val step and the final step. Results go to ``runs/grok/<name>.json``;
``report`` draws loss-vs-log10(step) PNGs and the summary table, ``compare`` the step-4 test table.
Checkpoints (opt-in, ``--ckpt-every N``): ``checkpoints/grok/<name>/last.pt`` (model, AdamW state, step, history, best-val
weights + step, minibatch permutation, torch/cuda/numpy/python RNG, args, data fingerprint; every N steps and at the
end, written atomically) and ``best.pt`` (best-val weights). ``--resume <name>`` continues last.pt up to a larger
``--steps`` with the same arguments (checked, as is the data fingerprint), appending to the history; the log-spaced
eval grid of the new total is used for the steps after the checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'model'))
OUT = os.path.join(ROOT, 'runs', 'grok')
CKPT = os.path.join(ROOT, 'checkpoints', 'grok')     # git-ignored
BARS_PER_YEAR = 7 * 252
H = 7                       # vol / barrier horizon (bars)
BARRIER_K = 0.5            # ~29/37/34% down/none/up on the 4 symbols (k=1.5 gives 86% "none")


# ============================================================================================ helpers
def log_steps(n_steps, n_points=150):
    """Sorted unique integer steps in [1, n_steps], log-spaced, always including 1 and n_steps."""
    s = np.unique(np.round(np.logspace(0, np.log10(max(n_steps, 1)), n_points)).astype(int))
    return [int(x) for x in s if 1 <= x <= n_steps]


def lr_at(step, lr, warmup, sched='const', total=None, min_ratio=0.0):
    """Linear warmup over ``warmup`` steps (step counted from 1), then constant (``sched='const'``) or cosine from lr
    to ``min_ratio`` x lr at step ``total`` (``'cosine'``)."""
    if warmup > 0 and step < warmup:
        return lr * step / warmup
    if sched == 'cosine' and total:
        pr = min(1.0, (step - warmup) / max(1, total - warmup))
        return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + np.cos(np.pi * pr)))
    return lr


def init_net(net, a):
    """Opt-in init rescaling (``model/init_scale.rescale_init``); a no-op with the defaults."""
    if (getattr(a, 'init_scale', 1.0) != 1.0 or getattr(a, 'head_zero', False) or getattr(a, 'res_scale', False)
            or getattr(a, 'emb_std', None)):
        from init_scale import rescale_init
        rescale_init(net, a.init_scale, a.head_zero, a.res_scale, a.emb_std)
    return net


def sched_lr(step, a):
    return lr_at(step, a.lr, a.warmup, getattr(a, 'sched', 'const'), a.steps, getattr(a, 'min_lr_ratio', 0.0))


def memorization_step(hist, key, thr, higher=True):
    """First logged step whose ``key`` reaches ``thr`` (>= if ``higher`` else <=); None if never."""
    for r in hist:
        v = r.get(key)
        if v is not None and ((v >= thr) if higher else (v <= thr)):
            return r['step']
    return None


def curve_summary(hist, val_key, mem_step, lower_is_better=True):
    """Early best (val optimum up to the memorization step), final, late best (after it) and the step gap."""
    sgn = 1 if lower_is_better else -1
    vals = [(r['step'], r[val_key]) for r in hist if r.get(val_key) is not None]
    best = min(vals, key=lambda x: sgn * x[1])
    out = {'best_step': best[0], 'best': best[1], 'final': vals[-1][1], 'final_step': vals[-1][0]}
    cut = mem_step if mem_step is not None else vals[-1][0]
    early = [v for v in vals if v[0] <= cut]
    late = [v for v in vals if v[0] > cut]
    eb = min(early, key=lambda x: sgn * x[1])
    out.update(early_best=eb[1], early_best_step=eb[0])
    if late:
        lb = min(late, key=lambda x: sgn * x[1])
        out.update(late_best=lb[1], late_best_step=lb[0],
                   late_beats_early=bool(sgn * lb[1] < sgn * eb[1]),
                   late_gain=float(sgn * (eb[1] - lb[1])),
                   steps_mem_to_late_best=int(lb[0] - mem_step))
    return out


class TinyTF:
    """Pre-norm Transformer encoder, no dropout; readout = last token. ``vocab`` -> token embedding, else linear
    input projection of ``nin`` features."""

    def __new__(cls, nin=None, vocab=None, nout=1, seq=3, d=128, layers=1, heads=4, ffn=4):
        import torch.nn as nn
        import torch

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.inp = nn.Embedding(vocab, d) if vocab else nn.Linear(nin, d)
                s.pos = nn.Parameter(torch.randn(1, seq, d) * 0.02)
                el = nn.TransformerEncoderLayer(d, heads, ffn * d, 0.0, batch_first=True, norm_first=True)
                s.enc = nn.TransformerEncoder(el, layers, enable_nested_tensor=False)
                s.norm = nn.LayerNorm(d); s.head = nn.Linear(d, nout)

            def forward(s, x):
                h = s.enc(s.inp(x) + s.pos[:, :x.shape[1]])
                return s.head(s.norm(h[:, -1]))
        return Net()


def make_opt(net, lr, wd, capturable=False):
    import torch
    return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98), capturable=capturable)


class Stepper:
    """One optimizer step on ``loss_of(*bufs)``. Eager while the lr still changes (warmup, run on a side stream when
    graphs are on); from the first constant-lr step on, the whole step (forward, backward, AdamW) is captured once in
    a CUDA graph and replayed (``graph=True``, CUDA only; same arithmetic, removes the per-kernel launch overhead).
    Call with the step's lr and the new contents of ``bufs`` (copied in place; omit to keep them)."""

    def __init__(self, net, opt, loss_of, bufs, graph):
        import torch
        self.torch, self.net, self.opt, self.loss_of, self.bufs = torch, net, opt, loss_of, bufs
        self.graph, self.g, self.lr = graph, None, None
        self.side = torch.cuda.Stream() if graph else None

    def __call__(self, lr, *vals):
        torch = self.torch
        for b, v in zip(self.bufs, vals):
            b.copy_(v)
        if self.g is not None and lr == self.lr:
            self.g.replay(); return self.static_loss
        for g in self.opt.param_groups:
            g['lr'] = lr
        if not self.graph:
            loss = self.loss_of(*self.bufs)
            self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step(); return loss.detach()
        if self.lr == lr:   # second step at this constant lr: capture (the capture itself runs nothing) + replay
            self.opt.zero_grad(set_to_none=True); torch.cuda.synchronize()
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                self.static_loss = self.loss_of(*self.bufs)
                self.static_loss.backward(); self.opt.step()
            self.static_loss = self.static_loss.detach()
            self.g.replay(); return self.static_loss
        self.lr = lr
        self.side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.side):
            loss = self.loss_of(*self.bufs)
            self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step(); loss = loss.detach()
        torch.cuda.current_stream().wait_stream(self.side)
        return loss


# ============================================================================================== modadd
def modadd_data(p, frac, seed):
    """All pairs (a, b) -> tokens [a, b, p] (p = '=' token), label (a + b) % p; random train/val split."""
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing='ij')
    a, b = a.ravel(), b.ravel()
    X = np.stack([a, b, np.full_like(a, p)], 1); y = (a + b) % p
    o = np.random.default_rng(seed).permutation(len(y)); n = int(round(frac * len(y)))
    return X[o[:n]], y[o[:n]], X[o[n:]], y[o[n:]]


def run_modadd(a):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(a.seed); dev = a.device
    Xtr, ytr, Xva, yva = modadd_data(a.p, a.frac, a.seed)
    Xtr, ytr, Xva, yva = (torch.as_tensor(v, device=dev) for v in (Xtr, ytr, Xva, yva))
    net = init_net(TinyTF(vocab=a.p + 1, nout=a.p, seq=3, d=a.dim, layers=a.layers, heads=4), a).to(dev)
    graph = a.graph and dev.startswith('cuda')
    opt = make_opt(net, a.lr, a.wd, capturable=graph)
    stepper = Stepper(net, opt, lambda X_, y_: F.cross_entropy(net(X_), y_), [Xtr, ytr], graph)
    hist, logset, t0, done_at = [], set(log_steps(a.steps)), time.time(), None
    for step in range(1, a.steps + 1):
        stepper(sched_lr(step, a))
        if step in logset or step % 1000 == 0:
            with torch.no_grad():
                lt = net(Xtr); lv = net(Xva)
                r = {'step': step, 'train_loss': F.cross_entropy(lt, ytr).item(),
                     'train_acc': (lt.argmax(1) == ytr).float().mean().item(),
                     'val_loss': F.cross_entropy(lv, yva).item(), 'val_acc': (lv.argmax(1) == yva).float().mean().item(),
                     'wnorm': float(sum((q.detach() ** 2).sum() for q in net.parameters()).sqrt())}
            hist.append(r)
            if r['val_acc'] >= 0.99 and done_at is None:
                done_at = step
            if a.stop_after and done_at is not None and step >= done_at + a.stop_after:
                break
    mem = memorization_step(hist, 'train_acc', 0.99)
    gen = memorization_step(hist, 'val_acc', 0.99)
    summ = {'mem_step': mem, 'gen_step': gen, 'gap_steps': (gen - mem) if (mem and gen) else None,
            'final': hist[-1], 'secs': time.time() - t0}
    save(a, {'kind': 'modadd', 'args': vars(a), 'hist': hist, 'summary': summ})
    print(json.dumps(summ), flush=True)


# =============================================================================================== stock
SETS = {'s4': lambda U: ['AAPL', 'GOOGL', 'QQQ', 'TQQQ'], 's16': lambda U: U[::4], 'u64': lambda U: list(U)}


def stock_data(a):
    """Window index (sym, t) + targets for train/val/test and the scaled feature base [n_sym, T, F] (numpy)."""
    import risk
    import pooled
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import pooled_exp as P
    frames, _, _ = P.universe_frames()
    feats = pickle.load(open(os.path.join(ROOT, 'runs', 'pooled', 'cache', 'feats_64_0_earnown.pkl'), 'rb'))
    syms = SETS[a.set](pooled.UNIVERSE)
    tr, va, L = P.fold_bounds(frames)[a.fold]
    cols = [c for c in feats[syms[0]].columns if not c.startswith('sym_')]
    raw = np.stack([feats[s][cols].values.astype(np.float32) for s in syms])            # [S, T, F0]
    lo = max(risk.WARM, a.window, tr - int(a.years * BARS_PER_YEAR)) if a.years > 0 else max(risk.WARM, a.window)
    hz = getattr(a, 'ret_h', H) if a.target == 'ret' else H     # purge = target horizon
    ranges = {'train': (lo, tr - hz), 'val': (tr, va - hz), 'test': (va, L - hz)}
    if a.target == 'vol':
        Y = np.stack([risk.future_logvol(frames[s]['close'].values, H)[0] for s in syms])
    elif a.target == 'ret':   # future log return log(close[t+h] / close[t]), NaN past the end
        Y = np.full((len(syms), len(frames[syms[0]])), np.nan)
        for i, s in enumerate(syms):
            lc = np.log(frames[s]['close'].values.astype(float)); Y[i, :len(lc) - hz] = lc[hz:] - lc[:-hz]
    else:
        sig = pooled.barrier_sigma({s: frames[s]['close'].values for s in syms}, tr, 'symbol')
        Y = np.stack([pooled.barrier_labels(frames[s]['close'].values, H, BARRIER_K, sig[s])[0] + 1 for s in syms])
    idx = {}
    for k, (b0, b1) in ranges.items():
        rows = []
        for i, s in enumerate(syms):
            t = np.arange(b0, b1)
            t = t[(feats[s]['last'].values[t] > 0) & np.isfinite(Y[i, t])]
            rows.append(np.stack([np.full(len(t), i), t], 1))
        idx[k] = np.concatenate(rows)
    trr = np.concatenate([raw[i, idx['train'][idx['train'][:, 0] == i, 1]] for i in range(len(syms))])
    mu, sd = np.nanmean(trr, 0), np.nanstd(trr, 0) + 1e-6
    base = np.nan_to_num(np.clip((raw - mu) / sd, -8, 8)).astype(np.float32)
    if len(syms) > 1:   # symbol one-hots
        base = np.concatenate([base, np.broadcast_to(np.eye(len(syms), dtype=np.float32)[:, None],
                                                     (len(syms), base.shape[1], len(syms)))], 2)
    return {'syms': syms, 'bounds': (tr, va, L), 'ranges': ranges, 'idx': idx, 'Y': Y, 'base': base,
            'n_feat': base.shape[2], 'cols': cols}


RESUME_KEYS = ('target', 'set', 'years', 'fold', 'window', 'dim', 'layers', 'bs', 'lr', 'wd', 'warmup', 'seed',
               'amp', 'ret_h', 'n_log', 'init_scale', 'head_zero', 'res_scale', 'emb_std', 'sched', 'min_lr_ratio')


def data_fingerprint(D, ym, ys):
    """sha1 over the split indices, the targets at those rows and the target scaling (resume check)."""
    import hashlib
    h = hashlib.sha1()
    for k in ('train', 'val', 'test'):
        ix = np.ascontiguousarray(D['idx'][k]); h.update(ix.tobytes())
        h.update(np.ascontiguousarray(D['Y'][ix[:, 0], ix[:, 1]], dtype=np.float64).tobytes())
    h.update(np.array([ym, ys, D['n_feat']], dtype=np.float64).tobytes())
    return h.hexdigest()


def ckpt_dir(name_or_path):
    """--resume value -> checkpoint directory (a run name under CKPT, a directory, or a .pt file inside one)."""
    if name_or_path.endswith('.pt'):
        return os.path.dirname(name_or_path)
    return name_or_path if os.path.isdir(name_or_path) else os.path.join(CKPT, name_or_path)


def atomic_save(obj, path):
    import torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'; torch.save(obj, tmp); os.replace(tmp, path)


def rng_state():
    import random
    import torch
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'numpy': np.random.get_state(), 'python': random.getstate()}


def set_rng_state(st):
    import random
    import torch
    torch.set_rng_state(st['torch'].cpu()); np.random.set_state(st['numpy']); random.setstate(st['python'])
    if st['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in st['cuda']])


def run_stock(a):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = a.device
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    D = stock_data(a); Y = D['Y']
    B = torch.as_tensor(D['base'], device=dev)
    ar = torch.arange(-a.window + 1, 1, device=dev)
    tens = {k: torch.as_tensor(v, device=dev) for k, v in D['idx'].items()}
    ytr_np = Y[D['idx']['train'][:, 0], D['idx']['train'][:, 1]]
    if a.target == 'vol':
        ym, ys = float(np.mean(ytr_np)), float(np.std(ytr_np))
    elif a.target == 'ret':     # scale only: 0 stays 0 (= the zero-return / persistence forecast)
        ym, ys = 0.0, float(np.std(ytr_np))
    else:
        ym, ys = 0.0, 1.0
    reg = a.target in ('vol', 'ret')

    def target(k):
        v = Y[D['idx'][k][:, 0], D['idx'][k][:, 1]]
        if reg:
            return torch.as_tensor((v - ym) / ys, dtype=torch.float32, device=dev)
        return torch.as_tensor(v, dtype=torch.long, device=dev)
    T = {k: target(k) for k in D['idx']}

    def X(ix):
        return B[ix[:, 0, None], ix[:, 1, None] + ar[None]]
    nout = 1 if reg else 3
    net = init_net(TinyTF(nin=D['n_feat'], nout=nout, seq=a.window, d=a.dim, layers=a.layers, heads=4), a).to(dev)
    graph = a.graph and dev.startswith('cuda')
    opt = make_opt(net, a.lr, a.wd, capturable=graph)

    amp = a.amp and dev.startswith('cuda')

    def fwd(model, x):   # bf16 autocast (cache off: CUDA-graph safe), fp32 outputs
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
            return model(x).float()

    def loss_fn(o, y):
        return F.mse_loss(o[:, 0], y) if reg else F.cross_entropy(o, y)

    def evaluate(k, model=None):
        model = model or net; ix, y = tens[k], T[k]; outs = []
        with torch.no_grad():
            for i in range(0, len(ix), a.eval_bs):
                outs.append(fwd(model, X(ix[i:i + a.eval_bs])))
        o = torch.cat(outs); r = {f'{k}_loss': loss_fn(o, y).item()}
        if a.target == 'sig':
            r[f'{k}_acc'] = (o.argmax(1) == y).float().mean().item()
        elif a.target == 'vol':
            r[f'{k}_r2'] = 1 - r[f'{k}_loss'] / max(float(y.var(unbiased=False)), 1e-12)
        else:   # ret: skill vs the zero-return forecast, directional accuracy on rows with y != 0
            r[f'{k}_r2'] = 1 - r[f'{k}_loss'] / max(float((y ** 2).mean()), 1e-12)
            nz = y != 0
            r[f'{k}_dacc'] = ((o[:, 0] > 0) == (y > 0))[nz].float().mean().item()
        return r, o
    ntr = len(tens['train']); bs = ntr if a.bs <= 0 else min(a.bs, ntr)
    print(f'[{a.name}] {len(D["syms"])} syms, train/val/test {ntr}/{len(tens["val"])}/{len(tens["test"])} samples, '
          f'{D["n_feat"]} feats, bs {bs}, params {sum(q.numel() for q in net.parameters())}', flush=True)
    fp = data_fingerprint(D, ym, ys)
    hist, t0, step0, prev_secs = [], time.time(), 0, 0.0
    best, best_state, best_step, perm, pos = None, None, None, None, ntr
    test_only = getattr(a, 'test_only', False)
    if a.resume or test_only:
        path = os.path.join(ckpt_dir(a.resume or a.name), 'last.pt')
        if not os.path.exists(path):
            raise SystemExit(f'resume: no checkpoint at {path}')
        ck = torch.load(path, map_location=dev, weights_only=False)
        bad = [f'{k}: checkpoint {ck["args"].get(k)!r} vs now {getattr(a, k, None)!r}' for k in RESUME_KEYS
               if ck['args'].get(k) != getattr(a, k, None)]
        if bad:
            raise SystemExit('resume: arguments differ from the checkpoint -> ' + '; '.join(bad))
        if ck['fingerprint'] != fp:
            raise SystemExit('resume: data split / targets differ from the checkpoint (fingerprint mismatch)')
        if getattr(a, 'sched', 'const') != 'const' and not test_only:
            raise SystemExit('resume: only the constant-lr schedule can be extended (cosine is planned over --steps)')
        if test_only:
            a.steps = ck['step']
        elif a.steps <= ck['step']:
            raise SystemExit(f'resume: --steps {a.steps} must exceed the checkpoint step {ck["step"]}')
        net.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        hist, best, best_step, step0 = ck['hist'], ck['best'], ck['best_step'], ck['step']
        best_state = ck['best_state']; prev_secs = ck['secs']
        perm = ck['perm'].to(dev) if ck['perm'] is not None else None; pos = ck['pos']
        set_rng_state(ck['rng'])
        print(f'[{a.name}] {"test only" if test_only else "resumed"} from {path} at step {step0} -> {a.steps}',
              flush=True)
    # log grid of the (new) total; on resume only the steps after the checkpoint
    logset = {s_ for s_ in log_steps(a.steps, a.n_log) if s_ > step0}
    cdir = os.path.join(CKPT, a.name)

    def checkpoint(step):
        atomic_save({'step': step, 'model': net.state_dict(), 'opt': opt.state_dict(), 'hist': hist, 'best': best,
                     'best_step': best_step, 'best_state': best_state, 'perm': perm, 'pos': pos, 'rng': rng_state(),
                     'args': vars(a), 'fingerprint': fp, 'syms': D['syms'], 'bounds': D['bounds'],
                     'ranges': D['ranges'], 'secs': prev_secs + time.time() - t0,
                     'lr_schedule': {'kind': f'linear warmup then {getattr(a, "sched", "const")}', 'lr': a.lr,
                                     'warmup': a.warmup, 'min_lr_ratio': getattr(a, 'min_lr_ratio', 0.0)}},
                    os.path.join(cdir, 'last.pt'))
    full = bs >= ntr
    bufs = ([X(tens['train']), T['train']] if full else
            [torch.zeros(bs, 2, dtype=torch.long, device=dev), T['train'][:bs].clone()])
    stepper = Stepper(net, opt, (lambda X_, y_: loss_fn(fwd(net, X_), y_)) if full else
                      (lambda ix_, y_: loss_fn(fwd(net, X(ix_)), y_)), bufs, graph)
    for step in range(step0 + 1, a.steps + 1):
        if full:
            loss = stepper(sched_lr(step, a))
        else:
            if pos + bs > ntr:
                perm, pos = torch.randperm(ntr, device=dev), 0
            sel = perm[pos:pos + bs]; pos += bs
            loss = stepper(sched_lr(step, a), tens['train'][sel], T['train'][sel])
        if step in logset:
            r = {'step': step, 'batch_loss': loss.item()}
            r.update(evaluate('train')[0]); r.update(evaluate('val')[0])
            r['wnorm'] = float(sum((q.detach() ** 2).sum() for q in net.parameters()).sqrt())
            hist.append(r)
            if best is None or r['val_loss'] < best:
                best, best_state = r['val_loss'], copy.deepcopy(net.state_dict())
                best_step = step
                if a.ckpt_every:
                    atomic_save({'step': step, 'model': best_state, 'val_loss': best, 'args': vars(a),
                                 'fingerprint': fp}, os.path.join(cdir, 'best.pt'))
            if len(hist) % 10 == 0:
                print(f'  step {step} ' + ' '.join(f'{k} {v:.4f}' for k, v in r.items() if k != 'step')
                      + f' {time.time() - t0:.0f}s', flush=True)
        if a.ckpt_every and (step % a.ckpt_every == 0 or step == a.steps):
            checkpoint(step)
    # memorization: train R^2 >= 0.9 (vol; for ret the skill vs zero) / train acc >= 0.95 (sig)
    mem = (memorization_step(hist, 'train_r2', a.mem_thr_vol) if reg
           else memorization_step(hist, 'train_acc', a.mem_thr_sig))
    summ = {'mem_step': mem, 'min_train_loss': min(r['train_loss'] for r in hist),
            'val_loss': curve_summary(hist, 'val_loss', mem)}
    if a.target == 'sig':
        summ['val_acc'] = curve_summary(hist, 'val_acc', mem, lower_is_better=False)
    if a.target == 'ret':
        summ['val_dacc'] = curve_summary(hist, 'val_dacc', mem, lower_is_better=False)
    # test only at the best-val and the final checkpoint (--no-test: not at all; --test-only later from the checkpoint)
    final_state = copy.deepcopy(net.state_dict()); preds = {}
    for name, st in (() if getattr(a, 'no_test', False) else (('best', best_state), ('final', final_state))):
        net.load_state_dict(st); r, o = evaluate('test')
        preds[name] = o.cpu().numpy()
        summ[f'test_{name}'] = r
    net.load_state_dict(final_state)
    summ['best_step'] = best_step
    summ['secs'] = prev_secs + time.time() - t0
    summ['resumed_from'] = step0 or None
    if preds:
        d = os.path.join(OUT, 'preds'); os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, f'{a.name}.npz'), idx=D['idx']['test'], ym=ym, ys=ys,
                            **{f'pred_{k}': v for k, v in preds.items()})
    save(a, {'kind': 'stock', 'args': vars(a), 'syms': D['syms'], 'bounds': D['bounds'], 'ranges': D['ranges'],
             'n': {k: len(v) for k, v in D['idx'].items()}, 'hist': hist, 'summary': summ})
    print(json.dumps(summ, default=float), flush=True)


def save(a, obj):
    os.makedirs(OUT, exist_ok=True)
    json.dump(obj, open(os.path.join(OUT, f'{a.name}.json'), 'w'), default=float, indent=1)


# ============================================================================================== report
def plot_run(r, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h = r['hist']; st = np.log10([x['step'] for x in h])
    ak = 'acc' if 'val_acc' in h[0] else 'dacc' if 'val_dacc' in h[0] else None
    acc = ak is not None
    fig, ax = plt.subplots(1, 2 if acc else 1, figsize=(11 if acc else 6, 4), squeeze=False)
    ax[0, 0].plot(st, [x['train_loss'] for x in h], label='train', color='#1f77b4')
    ax[0, 0].plot(st, [x['val_loss'] for x in h], label='val', color='#d62728')
    ax[0, 0].set_xlabel('log10(step)'); ax[0, 0].set_ylabel('loss'); ax[0, 0].legend()
    if r['kind'] == 'modadd':
        ax[0, 0].set_yscale('log')
    if acc:
        lab = 'acc' if ak == 'acc' else 'direction acc'
        ax[0, 1].plot(st, [x[f'train_{ak}'] for x in h], label=f'train {lab}', color='#1f77b4')
        ax[0, 1].plot(st, [x[f'val_{ak}'] for x in h], label=f'val {lab}', color='#d62728')
        ax[0, 1].set_xlabel('log10(step)'); ax[0, 1].legend()
    s = r['summary']; mem = s.get('mem_step')
    for a_ in ax.ravel():
        if mem:
            a_.axvline(np.log10(mem), color='gray', ls='--', lw=1)
        if s.get('best_step') or s.get('gen_step'):
            a_.axvline(np.log10(s.get('best_step') or s['gen_step']), color='green', ls=':', lw=1)
    what = 'val acc >= 0.99' if r['kind'] == 'modadd' else 'best val'
    fig.suptitle(f"{r['args']['name']}  (gray -- = memorization, green : = {what})", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def report_main(a):
    runs = []
    for f in sorted(os.listdir(OUT)):
        if f.endswith('.json') and not f.startswith('_'):
            r = json.load(open(os.path.join(OUT, f)))
            if isinstance(r, dict) and 'kind' in r:     # skip compare*.json
                runs.append(r)
    os.makedirs(os.path.join(OUT, 'plots'), exist_ok=True)
    lines = ['| run | steps | mem step | gen/best step | early best val | val peak after mem (step) | '
             'late best val (step) | final val | test@best | test@final | secs |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in runs:
        plot_run(r, os.path.join(OUT, 'plots', f"{r['args']['name']}.png"))
        s = r['summary']; n = r['args']['name']
        if r['kind'] == 'modadd':
            lines.append(f"| {n} | {r['hist'][-1]['step']} | {s['mem_step']} | {s['gen_step']} | - | - | - | "
                         f"acc {s['final']['val_acc']:.3f} | - | - | {s['secs']:.0f} |")
            continue
        v = s['val_loss']; key = 'test_loss'
        late = f"{v['late_best']:.4f} ({v['late_best_step']})" if 'late_best' in v else '-'
        post = [x for x in r['hist'] if s['mem_step'] and x['step'] > s['mem_step']]
        pk = max(post, key=lambda x: x['val_loss']) if post else None
        peak = f"{pk['val_loss']:.4f} ({pk['step']})" if pk else '-'
        extra = ''
        if 'val_acc' in s and 'test_best' in s:
            extra = f" / acc {s['test_best']['test_acc']:.3f}"
        if 'val_dacc' in s and 'test_best' in s:
            extra = f" / dir {s['test_best']['test_dacc']:.3f}"
        lines.append(f"| {n} | {v['final_step']} | {s['mem_step']} | {s['best_step']} | {v['early_best']:.4f} "
                     f"({v['early_best_step']}) | {peak} | {late} | {v['final']:.4f} | "
                     f"{s['test_best'][key] if 'test_best' in s else float('nan'):.4f}{extra} | "
                     f"{s['test_final'][key] if 'test_final' in s else float('nan'):.4f} | {s['secs']:.0f} |")
    open(os.path.join(OUT, 'report_auto.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def compare_main(a):
    """Test metrics of the grokking runs (best-val / final checkpoint) on their own test rows vs (i) the stored
    full-data baselines of ``runs/pooled/runs/<tag>/f<fold>.npz`` (vol: h7 column), (ii) a pooled HGB fitted on the
    same small train rows (features at t only), (iii) the train mean / train class prior."""
    import risk
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    rows, cache = [], {}
    for name in a.runs:
        r = json.load(open(os.path.join(OUT, f'{name}.json'))); ra = argparse.Namespace(**r['args'])
        P = np.load(os.path.join(OUT, 'preds', f'{name}.npz'))
        key = (ra.target, ra.set, ra.years, ra.fold, getattr(ra, 'ret_h', H))
        if key not in cache:
            D = stock_data(ra); B = D['base']
            Xs = {k: B[v[:, 0], v[:, 1]] for k, v in D['idx'].items()}
            ys = {k: D['Y'][v[:, 0], v[:, 1]] for k, v in D['idx'].items()}
            ref = {}
            if ra.target == 'vol':
                m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Xs['train'], ys['train'])
                ref['HGB same rows'] = m.predict(Xs['test']); ref['train mean'] = np.full(len(ys['test']), ys['train'].mean())
                tr = D['bounds'][0]
                for lab, tag in (('HAR-X full', 'uni_earn__harx'), ('HGB full', 'uni_earn__hgb'),
                                 ('TF 5-seed ens full', 'g_base_sens__tf')):
                    f = os.path.join(ROOT, 'runs', 'pooled', 'runs', tag, f'f{ra.fold}.npz')
                    if os.path.exists(f):
                        Z = np.load(f); ix = D['idx']['test']
                        ref[lab] = np.array([Z[D['syms'][i]][t - tr, 0] for i, t in ix])
            elif ra.target == 'ret':
                m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Xs['train'], ys['train'])
                ref['HGB same rows'] = m.predict(Xs['test']); ref['zero (persistence)'] = np.zeros(len(ys['test']))
                ref['train mean'] = np.full(len(ys['test']), ys['train'].mean())
            else:
                m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(Xs['train'], ys['train'])
                ref['HGB same rows'] = m.predict_proba(Xs['test'])
                pri = np.bincount(ys['train'].astype(int), minlength=3) / len(ys['train'])
                ref['train prior'] = np.tile(pri, (len(ys['test']), 1))
            cache[key] = (ys['test'], ref, D['idx']['test'])
        yt, ref, ix = cache[key]
        assert np.array_equal(ix, P['idx'])

        def metr(p):
            if ra.target == 'vol':
                return {'mse': float(np.mean((p - yt) ** 2))}
            if ra.target == 'ret':   # skill vs zero, direction accuracy (always-up = share of y > 0 among y != 0)
                nz = yt != 0; mse = float(np.mean((p - yt) ** 2))
                return {'mse': mse, 'skill_vs_zero': 1 - mse / float(np.mean(yt ** 2)),
                        'dir_acc': float(np.mean((p[nz] > 0) == (yt[nz] > 0))), 'always_up': float(np.mean(yt[nz] > 0))}
            pp = np.clip(p, 1e-7, 1); pp = pp / pp.sum(1, keepdims=True)
            return {'ce': float(-np.mean(np.log(pp[np.arange(len(yt)), yt.astype(int)]))),
                    'acc': float(np.mean(pp.argmax(1) == yt))}
        for ck in ('best', 'final'):
            o = P[f'pred_{ck}']
            p = o[:, 0] * float(P['ys']) + float(P['ym']) if ra.target in ('vol', 'ret') else _softmax(o)
            rows.append({'run': name, 'model': f'grok@{ck}', 'step': r['summary']['best_step'] if ck == 'best'
                         else r['hist'][-1]['step'], **metr(p)})
        for lab, p in ref.items():
            rows.append({'run': name, 'model': lab, 'step': '-', **metr(p)})
    seen, lines = set(), []
    for row in rows:
        k = (row['run'], row['model'])
        if k in seen:
            continue
        seen.add(k); lines.append('| ' + ' | '.join(f'{v:.4f}' if isinstance(v, float) else str(v) for v in row.values()) + ' |')
    print('\n'.join(lines))
    json.dump(rows, open(os.path.join(OUT, a.out), 'w'), indent=1)


def _softmax(o):
    e = np.exp(o - o.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('modadd', 'stock'):
        r = sub.add_parser(name)
        r.add_argument('--name', required=True)
        r.add_argument('--steps', type=int, default=100000)
        r.add_argument('--lr', type=float, default=1e-3)
        r.add_argument('--wd', type=float, default=1.0)
        r.add_argument('--warmup', type=int, default=100)
        r.add_argument('--layers', type=int, default=1 if name == 'modadd' else 2)
        r.add_argument('--dim', type=int, default=128 if name == 'modadd' else 32)
        r.add_argument('--seed', type=int, default=0)
        r.add_argument('--device', default='cuda')
        r.add_argument('--no-graph', dest='graph', action='store_false', help='eager steps (no CUDA graph)')
        r.add_argument('--out', default=None, help='results directory (default runs/grok)')
        r.add_argument('--sched', choices=['const', 'cosine'], default='const', help='after warmup: constant or cosine')
        r.add_argument('--min-lr-ratio', type=float, default=0.0, help='cosine floor as a fraction of lr')
        r.add_argument('--init-scale', type=float, default=1.0, help='alpha: multiply all >=2-D weights except pos')
        r.add_argument('--head-zero', action='store_true', help='zero-init the output head')
        r.add_argument('--res-scale', action='store_true', help='residual out-projections x 1/sqrt(2 layers)')
        r.add_argument('--emb-std', type=float, default=None, help='input projection / pos ~ N(0, emb_std)')
    m = sub.choices['modadd']
    m.add_argument('--p', type=int, default=97)
    m.add_argument('--frac', type=float, default=0.3)
    m.add_argument('--stop-after', type=int, default=0, help='stop this many steps after val acc first hits 0.99')
    s = sub.choices['stock']
    s.add_argument('--target', choices=['vol', 'sig', 'ret'], required=True)
    s.add_argument('--ret-h', type=int, default=7, help='ret: horizon h of log(close[t+h]/close[t]) (bars)')
    s.add_argument('--ckpt-every', type=int, default=0,
                   help='save checkpoints/grok/<name>/last.pt every N steps and at the end (+ best.pt); 0 = off')
    s.add_argument('--no-test', action='store_true', help='never evaluate test (sweeps: decide on val only)')
    s.add_argument('--test-only', action='store_true',
                   help='no training: load checkpoints/grok/<name>/last.pt (needs --ckpt-every) and evaluate test '
                        'once at its best-val and final weights')
    s.add_argument('--resume', default=None,
                   help='continue checkpoints/grok/<name>/last.pt (name, dir or .pt path) up to --steps (same args)')
    s.add_argument('--set', choices=list(SETS), default='s4')
    s.add_argument('--years', type=float, default=2.0, help='train years before the val start (0 = all)')
    s.add_argument('--fold', type=int, default=2)
    s.add_argument('--window', type=int, default=16)
    s.add_argument('--no-amp', dest='amp', action='store_false', help='fp32 instead of bf16 autocast')
    s.add_argument('--bs', type=int, default=0, help='0 = full batch')
    s.add_argument('--eval-bs', type=int, default=8192)
    s.add_argument('--n-log', type=int, default=120)
    s.add_argument('--mem-thr-vol', type=float, default=0.9, help='train R^2 that counts as memorized')
    s.add_argument('--mem-thr-sig', type=float, default=0.95, help='train accuracy that counts as memorized')
    sub.add_parser('report')
    c = sub.add_parser('compare')
    c.add_argument('runs', nargs='+')
    c.add_argument('--out', default='compare.json', help='file name under runs/grok/')
    a = ap.parse_args(argv)
    global OUT
    if getattr(a, 'out', None):
        OUT = a.out
    {'modadd': run_modadd, 'stock': run_stock, 'report': report_main, 'compare': compare_main}[a.cmd](a)


if __name__ == '__main__':
    main()
