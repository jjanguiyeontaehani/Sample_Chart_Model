"""Round 2 (training quality) and round 3 (speed) behaviour, on tiny synthetic data (CPU)."""
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import evaluate
import predict
import train
from labels import triple_barrier_labels, volatility_barriers
from model import ModelConfig, MultiHeadAttention, TransformerModel, apply_rotary_emb, create_attention_mask, \
    precompute_freqs_cis


def _write_ohlcv(path, n=400, seed=0, vol=0.02):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    pd.DataFrame({
        "Date": pd.date_range("2024-01-01 09:00:00", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
        "open": close * 1.001, "high": close * 1.004, "low": close * 0.996, "close": close,
        "volume": 1000.0 + np.arange(n) % 7 * 10,
    }).to_csv(path, index=False)
    return close


def _cfg(tmp_path, **kw):
    base = dict(
        window_size=12, future_offset=[1, 3, 7], barrier_horizon=5, batch_size=8,
        dim_model=16, dim_ff=32, num_layers=1, num_heads=2, dropout=0.0, epoch=1, device="cpu",
        split_ratios=(0.6, 0.2, 0.2), metrics_log_path=None, tb_vol_window=20,
    )
    base.update(kw)
    return ModelConfig(**base)


# ---------------------------------------------------------------------------
# Early stopping + best checkpoint
# ---------------------------------------------------------------------------


def test_early_stopping_stops_and_saves_best_weights(tmp_path, monkeypatch):
    csv = tmp_path / "ES.csv"
    _write_ohlcv(csv)
    ckpt = tmp_path / "best.pt"
    cfg = _cfg(tmp_path, epoch=20, early_stopping_patience=2, checkpoint_path=str(ckpt))
    loaders = train.load_multiscale_stock_data([str(csv)], config=cfg, preprocessed_dir=None)

    scripted = [1.0, 0.5, 0.6, 0.7, 0.8, 0.9]  # best at epoch 2, then 2 epochs without improvement
    snapshots = []
    real = train.evaluate_objective

    def fake_objective(model, *args, **kwargs):
        real(model, *args, **kwargs)  # still exercise the real code path
        snapshots.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        v = scripted[len(snapshots) - 1]
        return {"total": v, "price": v, "signal": 0.0, "change": 0.0}

    monkeypatch.setattr(train, "evaluate_objective", fake_objective)
    model = TransformerModel(cfg)
    out_model, train_hist, val_hist, history, _, info = train.train_model(model, *loaders, cfg)

    assert info["epochs_run"] == 4 and info["stopped_early"] and info["best_epoch"] == 2
    assert val_hist == scripted[:4] and len(history["train"]) == 4
    assert set(history["train"][0]) == {"total", "price", "signal", "change"}
    best = snapshots[1]
    for k, v in out_model.state_dict().items():
        assert torch.equal(v, best[k]), k
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    for k, v in saved["model_state_dict"].items():
        assert torch.equal(v, best[k]), k
    assert not all(torch.equal(snapshots[3][k], best[k]) for k in best), "weights kept training after best"
    assert saved["extra"]["best_epoch"] == 2


def test_test_split_evaluated_once(tmp_path, monkeypatch):
    csv = tmp_path / "T1.csv"
    _write_ohlcv(csv)
    cfg = _cfg(tmp_path, epoch=2)
    tr, va, te = train.load_multiscale_stock_data([str(csv)], config=cfg, preprocessed_dir=None)
    calls = []
    real = train.evaluate_model
    monkeypatch.setattr(train, "evaluate_model",
                        lambda m, dl, **kw: calls.append(kw["split_name"]) or real(m, dl, **kw))
    train.train_model(TransformerModel(cfg), tr, va, te, cfg)
    assert calls.count("test") == 1
    assert calls.count("val") == 2  # argmax pass for threshold selection + final report


# ---------------------------------------------------------------------------
# Optimizer: warmup + cosine, weight-decay groups
# ---------------------------------------------------------------------------


def test_warmup_cosine_lr_values():
    total, warm, floor = 100, 10, 0.1
    m = [train.lr_multiplier(s, total, warm, floor) for s in range(120)]
    assert m[0] == pytest.approx(0.1) and m[4] == pytest.approx(0.5) and m[9] == pytest.approx(1.0)
    assert m[10] == pytest.approx(1.0)  # cosine starts at the peak
    assert m[55] == pytest.approx(floor + (1 - floor) * 0.5)  # halfway through the cosine
    assert m[100] == pytest.approx(floor) and m[119] == pytest.approx(floor)
    assert all(a >= b - 1e-12 for a, b in zip(m[10:], m[11:]))  # monotone decay

    cfg = ModelConfig(device="cpu", epoch=2, learning_rate=1e-3, min_learning_rate=1e-4, warmup_ratio=0.25,
                      dim_model=16, dim_ff=32, num_heads=2)
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    sched, kind = train.build_scheduler(opt, cfg, steps_per_epoch=10)  # total 20, warmup 5
    assert kind == "step"
    lrs = []
    for _ in range(20):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(2e-4) and lrs[4] == pytest.approx(1e-3)
    assert lrs[-1] == pytest.approx(train.lr_multiplier(19, 20, 5, 0.1) * 1e-3)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)


def test_no_weight_decay_for_norm_and_bias(tiny_config):
    model = TransformerModel(tiny_config)
    decay, no_decay = train.build_param_groups(model, 0.05)
    assert decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    names = {id(p): n for n, p in model.named_parameters()}
    nd = {names[id(p)] for p in no_decay["params"]}
    d = {names[id(p)] for p in decay["params"]}
    assert all(n.endswith(".bias") or "norm" in n or "embedding" in n for n in nd)
    assert "symbol_embedding.weight" in nd and "session_embedding.weight" in nd
    assert any("norm" in n for n in nd) and any(n.endswith(".bias") for n in nd)
    assert all(p.ndim >= 2 for p in decay["params"])
    assert "layers.0.attention.qkv_proj.weight" in d and "conv1d.conv.weight" in d
    assert len(nd) + len(d) == len(list(model.parameters()))


# ---------------------------------------------------------------------------
# SDPA vs the previous manual attention
# ---------------------------------------------------------------------------


def test_attention_dropout_is_separate(tiny_config):
    tiny_config.dropout, tiny_config.attention_dropout = 0.3, 0.0
    m = TransformerModel(tiny_config)
    assert m.layers[0].attention.dropout.p == 0.0 and m.layers[0].dropout1.p == 0.3


def _manual_attention(attn, x, freqs_cis, mask=None):
    """The pre-SDPA implementation (matmul + masked_fill + softmax + dropout)."""
    b, t, _ = x.size()
    q, k, v = (z.view(b, t, attn.num_heads, attn.dim_head).transpose(1, 2) for z in attn.qkv_proj(x).chunk(3, dim=-1))
    q, k = apply_rotary_emb(q, freqs_cis), apply_rotary_emb(k, freqs_cis)
    scores = torch.matmul(q, k.transpose(-2, -1)) * attn.dim_head ** -0.5
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    out = torch.matmul(attn.dropout(F.softmax(scores, dim=-1)), v)
    return attn.out_proj(out.transpose(1, 2).contiguous().view(b, t, attn.dim_model))


@pytest.mark.parametrize("use_mask", [False, True])
def test_sdpa_matches_manual_attention(tiny_config, use_mask):
    torch.manual_seed(1)
    attn = MultiHeadAttention(tiny_config).eval()
    x = torch.randn(3, tiny_config.window_size, tiny_config.dim_model)
    freqs = precompute_freqs_cis(tiny_config.window_size, tiny_config.dim_head)
    mask = create_attention_mask(x + 1.0) if use_mask else None  # causal (no padding rows)
    causal = create_attention_mask(x + 1.0)  # mask=None means causal attention (is_causal=True)
    with torch.no_grad():
        ref = _manual_attention(attn, x, freqs, causal)
        out = attn(x, freqs, mask=mask)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_debug_checks_flag(tiny_config):
    x = torch.rand(2, tiny_config.window_size, tiny_config.input_size)
    x[0, 3, 0] = float("nan")
    TransformerModel(tiny_config).eval()([x])  # default: no check, NaN just propagates
    tiny_config.debug_checks = True
    with pytest.raises(AssertionError, match="non-finite"):
        TransformerModel(tiny_config).eval()([x])


# ---------------------------------------------------------------------------
# Data feeding
# ---------------------------------------------------------------------------


def test_device_loader_matches_dataset_items(tmp_path):
    a, b = tmp_path / "A.csv", tmp_path / "B.csv"
    _write_ohlcv(a, seed=1)
    _write_ohlcv(b, seed=2)
    cfg = _cfg(tmp_path)
    _, va, _ = train.load_multiscale_stock_data([str(a), str(b)], config=cfg, preprocessed_dir=None)
    ref = train.collate_fn_global([va.dataset[i] for i in range(len(va.dataset))])
    got = list(va)
    assert len(got) == len(va) == math.ceil(len(va.dataset) / cfg.batch_size)
    cat = lambda key: torch.cat([g[key] if key in g else g["labels"][key] for g in got])  # noqa: E731
    torch.testing.assert_close(torch.cat([g["input"][0] for g in got]), ref["input"][0])
    for key in ("price", "signal", "change"):
        torch.testing.assert_close(cat(key), ref["labels"][key])
    torch.testing.assert_close(cat("close_window"), ref["close_window"])


# ---------------------------------------------------------------------------
# Volatility-scaled triple barrier
# ---------------------------------------------------------------------------


def test_volatility_barriers_are_causal_and_scaled():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    pt, sl = volatility_barriers(close, horizon=9, window=20, k_pt=2.0, k_sl=1.0)
    assert np.isnan(pt[:20]).all() and np.isfinite(pt[20:]).all()
    t = 150
    lr = np.log(close[t - 19:t + 1] / close[t - 20:t])
    assert pt[t] == pytest.approx(2.0 * lr.std(ddof=1) * 3.0)
    assert sl[t] == pytest.approx(lr.std(ddof=1) * 3.0)
    bumped = close.copy()
    bumped[t + 1:] *= 1.5  # future change must not move sigma_t
    pt2, _ = volatility_barriers(bumped, horizon=9, window=20, k_pt=2.0, k_sl=1.0)
    np.testing.assert_array_equal(pt2[:t + 1], pt[:t + 1])

    labels, tb = triple_barrier_labels(close, pt, sl, horizon=9, mark_incomplete=True)
    assert np.isnan(labels[:20]).all() and np.isnan(tb[:20]).all()
    known = labels[np.isfinite(labels)]
    assert set(np.unique(known)) <= {-1.0, 0.0, 1.0} and (known != 0).mean() > 0.2
    with pytest.raises(ValueError, match="mark_incomplete"):
        triple_barrier_labels(close, pt, sl, horizon=9)


# ---------------------------------------------------------------------------
# Signal thresholds chosen on val
# ---------------------------------------------------------------------------


def test_apply_and_select_signal_thresholds():
    probs = np.array([[0.5, 0.2, 0.3], [0.1, 0.3, 0.6], [0.3, 0.4, 0.3], [0.45, 0.1, 0.45]])
    np.testing.assert_array_equal(evaluate.apply_signal_thresholds(probs), [-1, 1, 0, -1])
    np.testing.assert_array_equal(evaluate.apply_signal_thresholds(probs, [0.4, 0.4]), [-1, 1, 0, 1])
    np.testing.assert_array_equal(evaluate.apply_signal_thresholds(probs, [0.9, 0.9]), [0, 0, 0, 0])

    # hold is predicted by argmax everywhere, but buy/sell probs still rank the truth
    rng = np.random.default_rng(0)
    y = rng.choice([-1, 0, 1], size=300)
    probs = np.full((300, 3), 0.25)
    probs[:, 1] = 0.5
    probs[y == 1] = [0.25, 0.40, 0.35]
    probs[y == -1] = [0.35, 0.40, 0.25]
    res = {"_signal_probs": probs, "_true_signals": y, "_last_closes": np.linspace(1, 2, 300), "_segments": None}
    sel = evaluate.select_signal_thresholds(res, mode="val_f1")
    assert sel["score"] == pytest.approx(1.0) and sel["argmax_score"] < 0.5
    assert sel["thresholds"] == [0.35, 0.35]  # ties -> highest separating threshold
    sel_r = evaluate.select_signal_thresholds(res, mode="val_return")
    assert sel_r["mode"] == "val_return" and len(sel_r["thresholds"]) == 2


def test_thresholds_saved_and_used_by_predict(tmp_path):
    csv = tmp_path / "P.csv"
    _write_ohlcv(csv)
    ckpt = tmp_path / "m.pt"
    cfg = _cfg(tmp_path, epoch=1, checkpoint_path=str(ckpt))
    loaders = train.load_multiscale_stock_data([str(csv)], config=cfg, preprocessed_dir=None)
    *_, info = train.train_model(TransformerModel(cfg), *loaders, cfg)
    th = info["signal_threshold_selection"]["thresholds"]
    assert cfg.signal_thresholds == th
    assert info["test_eval"]["signal_decision"] == {"rule": "thresholds", "thresholds": th}
    _, cfg2, _ = evaluate.load_checkpoint(str(ckpt), device="cpu")
    assert cfg2.signal_thresholds == th
    pred = predict.main(["--checkpoint", str(ckpt), "--data", str(csv), "--device", "cpu"])
    assert pred["signal_thresholds"] == th
    probs = np.array([[pred["signal_probs"][k] for k in ("sell", "hold", "buy")]])
    assert pred["signal"] == int(evaluate.apply_signal_thresholds(probs, th)[0])


# ---------------------------------------------------------------------------
# Multi-seed x walk-forward aggregation
# ---------------------------------------------------------------------------


def test_walk_forward_lengths_expand():
    lengths = [train.walk_forward_length(1000, f, 3, (0.7, 0.15, 0.15)) for f in range(3)]
    assert lengths == [700, 850, 1000]


def test_multi_seed_walk_forward_aggregate_record(tmp_path):
    csv = tmp_path / "MS.csv"
    _write_ohlcv(csv, n=600)
    log = tmp_path / "runs" / "metrics.jsonl"
    cfg = _cfg(tmp_path, epoch=1, num_seeds=2, walk_forward_folds=2, seed=5,
               metrics_log_path=str(log), checkpoint_path=str(tmp_path / "ck" / "m.pt"))
    runs, aggs = train.run_experiments(cfg, [str(csv)], log_dir=None, preprocessed_dir=None)
    assert [(r["seed"], r["fold"]) for r in runs] == [(5, 0), (6, 0), (5, 1), (6, 1)]
    assert (tmp_path / "ck" / "m_seed6_fold1.pt").exists()
    # each fold's test split ends later than the previous one (expanding window)
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    per_run = [r for r in records if r.get("record_type") != "aggregate"]
    agg = [r for r in records if r.get("record_type") == "aggregate"]
    assert len(per_run) == 8 and [r["split_name"] for r in agg] == ["val", "test"]
    assert {r["metadata"]["fold"] for r in per_run} == {0, 1}
    for rec in agg:
        assert rec["n_runs"] == 4
        for key in ("loss.total", "loss.signal", "classification.macro_f1", "backtest.strategy_return",
                    "aggregate.skill_score"):
            m = rec["metrics"][key]
            assert set(m) == {"mean", "std", "n", "values"} and m["n"] == 4
            assert m["mean"] == pytest.approx(np.mean(m["values"]))
            assert m["std"] == pytest.approx(np.std(m["values"], ddof=1))
    assert aggs["test"]["loss.total"]["n"] == 4


def test_checkpoint_config_without_new_fields_keeps_legacy_label_mode():
    cfg = evaluate._config_from_dict({"dropout": 0.15, "dim_model": 16, "dim_ff": 32, "num_heads": 2}, device="cpu")
    assert cfg.barrier_mode == "fixed" and cfg.attention_dropout == 0.15
    cfg2 = evaluate._config_from_dict({"barrier_mode": "volatility", "attention_dropout": 0.0}, device="cpu")
    assert cfg2.barrier_mode == "volatility" and cfg2.attention_dropout == 0.0
