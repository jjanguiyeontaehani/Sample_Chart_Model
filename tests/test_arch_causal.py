"""Round 3 architecture: causal model + dense loss, causal conv / patching, symbol + calendar
embeddings, checkpoint v3. Tiny synthetic data on CPU only (no real-data training)."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

import evaluate
import predict
import train
from model import FocalLoss, ModelConfig, TransformerModel, model_context_kwargs, precompute_freqs_cis
from preprocessing import (
    SeriesData,
    build_symbol_vocab,
    calendar_features,
    dense_targets,
    dense_window_ends,
    symbol_index,
    symbol_key,
)


def _cfg(**kw):
    base = dict(
        window_size=12, future_offset=[1, 3, 7], barrier_horizon=5, batch_size=8,
        dim_model=16, dim_ff=32, num_layers=2, num_heads=2, dropout=0.0, epoch=1, device="cpu",
        split_ratios=(0.6, 0.2, 0.2), metrics_log_path=None, tb_vol_window=20, min_context=4,
    )
    base.update(kw)
    return ModelConfig(**base)


def _write_ohlcv(path, n=400, seed=0, vol=0.02, freq="h"):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    pd.DataFrame({
        "Date": pd.date_range("2024-01-01 09:00:00", periods=n, freq=freq).strftime("%Y-%m-%d %H:%M:%S"),
        "open": close * 1.001, "high": close * 1.004, "low": close * 0.996, "close": close,
        "volume": 1000.0 + np.arange(n) % 7 * 10,
    }).to_csv(path, index=False)
    return close


def _random_calendar(b, t):
    cal = torch.zeros(b, t, 3)
    cal[..., 0] = torch.randint(0, 7, (b, t)).float()
    cal[..., 1] = torch.randint(0, 5, (b, t)).float()
    cal[..., 2] = torch.rand(b, t) * 4
    return cal


# ---------------------------------------------------------------------------
# 1. Causality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("patch_len", [1, 3])
def test_outputs_at_or_before_t_ignore_inputs_after_t(patch_len):
    torch.manual_seed(0)
    cfg = _cfg(patch_len=patch_len, symbol_vocab=["AAA", "BBB"])
    model = TransformerModel(cfg).eval()
    b, w = 3, cfg.window_size
    x = torch.randn(b, w, cfg.input_size)
    cal = _random_calendar(b, w)
    sym = torch.tensor([1, 2, 0])
    freqs = precompute_freqs_cis(w, cfg.dim_head)
    with torch.no_grad():
        ref = model([x], freqs_cis=freqs, symbol_ids=sym, calendar=cal, all_positions=True)
        n_tok = w // patch_len
        assert ref[0].shape == (b, n_tok, len(cfg.future_offset))
        for t in range(w - 1):  # change every bar after t (features AND calendar)
            x2, cal2 = x.clone(), cal.clone()
            x2[:, t + 1:] += torch.randn_like(x2[:, t + 1:]) * 5
            cal2[:, t + 1:, 2] += 3.0
            out = model([x2], freqs_cis=freqs, symbol_ids=sym, calendar=cal2, all_positions=True)
            # tokens whose last bar is <= t are unaffected
            last_ok = (t + 1) // patch_len  # number of tokens ending at or before bar t
            for r, o in zip(ref, out):
                torch.testing.assert_close(o[:, :last_ok], r[:, :last_ok], rtol=0, atol=1e-5)
                if last_ok < n_tok:
                    assert not torch.allclose(o[:, last_ok:], r[:, last_ok:], atol=1e-4)


def test_causal_conv_alone_only_looks_back():
    torch.manual_seed(0)
    model = TransformerModel(_cfg())
    x = torch.randn(2, 10, model.input_size)
    ref = model.conv1d(x)
    x2 = x.clone()
    x2[:, 6:] = 100.0
    out = model.conv1d(x2)
    torch.testing.assert_close(out[:, :6], ref[:, :6])
    assert not torch.allclose(out[:, 6], ref[:, 6])
    # kernel 3 with left padding: position 0 depends only on bar 0
    x3 = x.clone()
    x3[:, 1:] = 0.0
    torch.testing.assert_close(model.conv1d(x3)[:, 0], ref[:, 0])


# ---------------------------------------------------------------------------
# 2. Last-position semantics and dense targets / masks
# ---------------------------------------------------------------------------


def test_last_position_matches_all_positions_and_shapes():
    torch.manual_seed(0)
    cfg = _cfg()
    model = TransformerModel(cfg).eval()
    x = torch.randn(4, cfg.window_size, cfg.input_size)
    with torch.no_grad():
        p, s, c = model([x])
        pa, sa, ca = model([x], all_positions=True)
    assert p.shape == (4, 3) and s.shape == (4, 3) and c.shape == (4,)
    assert pa.shape == (4, 12, 3) and sa.shape == (4, 12, 3) and ca.shape == (4, 12)
    torch.testing.assert_close(p, pa[:, -1])
    torch.testing.assert_close(s, sa[:, -1])
    torch.testing.assert_close(c, ca[:, -1])


def _series(n=60, seed=0, horizon=5):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    labels = rng.choice([-1.0, 0.0, 1.0], size=n)
    labels[:3] = np.nan  # e.g. volatility warm-up
    tb = rng.normal(0, 0.01, n)
    tb[:3] = np.nan
    ts = pd.date_range("2024-01-01 09:00", periods=n, freq="h").to_numpy(dtype="datetime64[ns]").astype("int64") / 1e9
    return SeriesData("SYM", ts, close, rng.normal(size=(n, 2)), labels, tb, 0)


def test_dense_targets_mask_excludes_positions_crossing_slice_end():
    full = _series(n=80)
    part = full.slice(slice(10, 50))  # split slice: labels were computed on the full series
    n = len(part)
    d = dense_targets(part, [1, 3, 7], barrier_horizon=5)
    t = np.arange(n)
    for i, k in enumerate([1, 3, 7]):
        np.testing.assert_array_equal(d["price_mask"][:, i], t + k < n)
        ok = d["price_mask"][:, i]
        np.testing.assert_allclose(d["price"][ok, i], np.log(part.close[t[ok] + k] / part.close[t[ok]]))
        assert (d["price"][~ok, i] == 0).all()
    # barrier window t+1..t+5 must stay inside the slice even though the label is finite
    assert np.isfinite(part.labels[n - 5:]).all()
    np.testing.assert_array_equal(d["signal_mask"], t + 5 < n)
    np.testing.assert_array_equal(d["change_mask"], t + 5 < n)
    # NaN labels (warm-up) are masked too
    d0 = dense_targets(full.slice(slice(0, 40)), [1, 3, 7], 5)
    assert not d0["signal_mask"][:3].any() and not d0["change_mask"][:3].any()
    ends = dense_window_ends(n, 12, [1, 3, 7])
    assert ends[0] == 11 and ends[-1] == n - 2


def test_dense_train_loader_never_uses_targets_beyond_split_end(tmp_path):
    csv = tmp_path / "AAA.csv"
    _write_ohlcv(csv)
    cfg = _cfg()
    tr, va, _ = train.load_multiscale_stock_data([str(csv)], config=cfg, preprocessed_dir=None)
    assert tr.dense and not va.dense
    ds = tr.dataset
    n_local = len(ds.series)
    # more windows than the last-position samples: also the tail windows with short horizons
    assert tr.n_samples == len(dense_window_ends(n_local, 12, [1, 3, 7])) > len(ds.decision_bars)
    seen_masked_tail = False
    for batch in tr:
        rows = (batch["input"][0].shape[0], 12)
        assert batch["dense"]["price"].shape == (rows[0], 12, 3)
        assert batch["calendar"].shape == (rows[0], 12, 3) and batch["symbol"].shape == (rows[0],)
    # recompute token rows to check the mask against the split bounds
    starts = tr.starts.numpy()
    tok_rows = starts[:, None] + np.arange(12)[None, :]
    pm = tr.dense_rows["price_mask"].numpy()[tok_rows]  # (S, T, K)
    for i, k in enumerate([1, 3, 7]):
        assert not pm[..., i][tok_rows + k >= n_local].any()
        seen_masked_tail |= (~pm[..., i]).any()
    sm = tr.dense_rows["signal_mask"].numpy()[tok_rows]
    assert not sm[tok_rows + cfg.barrier_horizon >= n_local].any()
    assert seen_masked_tail
    # dense targets at a last-position sample's decision bar equal its last-position targets
    d = ds.dense_arrays()
    for j, tbar in enumerate(ds.decision_bars[:20]):
        np.testing.assert_allclose(d["price"][tbar], ds.price_targets[j], rtol=1e-6)
        assert d["signal"][tbar] == ds.signal_targets[j]
        assert d["change"][tbar] == pytest.approx(ds.change_targets[j], rel=1e-6)


def test_dense_loss_masking_and_min_context():
    torch.manual_seed(0)
    cfg = _cfg(min_context=4)
    model = TransformerModel(cfg).eval()
    b, w, k = 3, 12, 3
    x = torch.randn(b, w, cfg.input_size)
    dense = {
        "price": torch.randn(b, w, k), "price_mask": torch.ones(b, w, k, dtype=torch.bool),
        "signal": torch.randint(-1, 2, (b, w)).float(), "signal_mask": torch.ones(b, w, dtype=torch.bool),
        "change": torch.randn(b, w), "change_mask": torch.ones(b, w, dtype=torch.bool),
    }
    dense["price_mask"][:, -2:, 2] = False
    dense["signal_mask"][0, 8:] = False
    loss_fn = FocalLoss(alpha=torch.tensor([1.0, 0.5, 2.0]), gamma=0.0)
    batch = {"input": [x], "dense": dense, "labels": {}}
    losses, bsz = train.compute_losses(model, batch, None, cfg, loss_fn)
    assert bsz == b and torch.isfinite(losses).all()

    # masked / pre-min_context entries do not matter
    poisoned = {kk: v.clone() for kk, v in dense.items()}
    poisoned["price"][:, -2:, 2] = 1e6
    poisoned["price"][:, :4] = 1e6
    poisoned["signal"][0, 8:11] = -1.0 - poisoned["signal"][0, 8:11]  # different (masked) classes
    losses2, _ = train.compute_losses(model, {"input": [x], "dense": poisoned, "labels": {}}, None, cfg, loss_fn)
    torch.testing.assert_close(losses2, losses)

    # explicit reference for the price loss
    with torch.no_grad():
        out = model([x], all_positions=True)[0]
    wpos = train.dense_position_weights(w, cfg, "cpu")
    assert wpos[:4].sum() == 0 and wpos[4:].min() == 1
    m = dense["price_mask"].float() * wpos[None, :, None]
    ref = ((out - dense["price"]) ** 2 * m).sum() / m.sum()
    assert losses[1].item() == pytest.approx(ref.item(), rel=1e-5)

    # min_context larger than the window: only the last position is used
    big = _cfg(min_context=100)
    wbig = train.dense_position_weights(w, big, "cpu")
    assert wbig.tolist() == [0.0] * 11 + [1.0]
    lin = train.dense_position_weights(w, _cfg(min_context=0, dense_weighting="linear"), "cpu")
    assert lin[-1] == pytest.approx(1.0) and lin[0] == pytest.approx(1 / 12)


def test_focal_sample_weight_all_ones_equals_mean():
    torch.manual_seed(0)
    logits, y = torch.randn(10, 3), torch.randint(0, 3, (10,))
    fl = FocalLoss(alpha=torch.tensor([1.0, 2.0, 0.5]), gamma=1.5)
    assert fl(logits, y, sample_weight=torch.ones(10)).item() == pytest.approx(fl(logits, y).item())


# ---------------------------------------------------------------------------
# 3. Symbol vocab / UNK
# ---------------------------------------------------------------------------


def test_symbol_keys_vocab_and_unk():
    assert symbol_key("data/AAPL_1h_2023-08-15_2025-08-14.csv") == "AAPL"
    assert symbol_key("TQQQ_1h_2023-08-15_2025-08-14 copy") == "TQQQ"
    vocab = build_symbol_vocab(["QQQ_1h_x", "AAPL_1h_y", "qqq_1d"])
    assert vocab == ["AAPL", "QQQ"]
    assert symbol_index(vocab, "x/QQQ_1h.csv") == 2 and symbol_index(vocab, "MSFT_1h") == 0
    assert symbol_index(None, "AAPL") == 0


def test_model_maps_unknown_ids_to_unk_and_dropout_only_in_training():
    torch.manual_seed(0)
    cfg = _cfg(symbol_vocab=["AAA", "BBB"], symbol_dropout=0.0)
    model = TransformerModel(cfg).eval()
    assert model.symbol_embedding.num_embeddings == 3
    x = torch.randn(2, 12, cfg.input_size)
    with torch.no_grad():
        unk = model([x], symbol_ids=torch.tensor([0, 0]))[0]
        oov = model([x], symbol_ids=torch.tensor([7, -1]))[0]
        none = model([x])[0]
        known = model([x], symbol_ids=torch.tensor([1, 2]))[0]
    torch.testing.assert_close(oov, unk)
    torch.testing.assert_close(none, unk)
    assert not torch.allclose(known, unk)
    # symbol switch off: no table
    assert TransformerModel(_cfg(use_symbol_embedding=False)).symbol_embedding is None


def test_vocab_from_train_split_only_cross_symbol(tmp_path):
    paths = []
    for i, name in enumerate(("AAA_1h", "BBB_1h", "CCC_1h")):
        p = tmp_path / f"{name}.csv"
        _write_ohlcv(p, seed=i)
        paths.append(str(p))
    cfg = _cfg(split_mode="cross_symbol")
    tr, va, te = train.load_multiscale_stock_data(paths, config=cfg, preprocessed_dir=None)
    assert cfg.symbol_vocab == ["AAA"]
    assert tr.dataset.symbol_id == 1 and va.dataset.symbol_id == 0 and te.dataset.symbol_id == 0
    assert set(next(iter(va))["symbol"].tolist()) == {0}

    cfg2 = _cfg()
    tr2, va2, _ = train.load_multiscale_stock_data(paths[:2], config=cfg2, preprocessed_dir=None)
    assert cfg2.symbol_vocab == ["AAA", "BBB"]
    assert [d.symbol_id for d in va2.dataset.datasets] == [1, 2]
    assert set(va2.symbol.tolist()) == {1, 2}


# ---------------------------------------------------------------------------
# 4. Calendar features
# ---------------------------------------------------------------------------


def test_calendar_features_session_weekday_and_gaps():
    # hourly bars 14:00..20:00 (7 per day), Thu 2024-01-04 .. Tue 2024-01-09 (weekend skipped)
    days = ["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"]
    stamps = [pd.Timestamp(f"{d} {h:02d}:00") for d in days for h in range(14, 21)]
    ts = np.array([(s - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s") for s in stamps])
    cal = calendar_features(ts)
    assert cal.shape == (28, 3) and cal.dtype == np.float32
    np.testing.assert_array_equal(cal[:, 0], np.tile(np.arange(7), 4))
    np.testing.assert_array_equal(cal[:, 1], np.repeat([3, 4, 0, 1], 7))  # Thu Fri Mon Tue
    gaps = np.expm1(cal[:, 2].astype(np.float64))
    assert gaps[0] == 0.0
    np.testing.assert_allclose(gaps[1:7], 1.0, rtol=1e-5)
    assert gaps[7] == pytest.approx(18.0, rel=1e-5)  # overnight Thu 20:00 -> Fri 14:00
    assert gaps[14] == pytest.approx(66.0, rel=1e-5)  # weekend Fri 20:00 -> Mon 14:00
    # causal: changing a later timestamp does not change earlier rows
    ts2 = ts.copy()
    ts2[20:] += 3600 * 5
    np.testing.assert_array_equal(calendar_features(ts2)[:20], cal[:20])
    # session index is clipped to 23 (e.g. 15-minute bars)
    many = np.arange(40) * 900.0
    assert calendar_features(many)[:, 0].max() == 23


def test_prepare_series_calendar_survives_warmup_and_slicing(tmp_path):
    csv = tmp_path / "CAL_1h.csv"
    _write_ohlcv(csv, n=300)
    cfg = _cfg()
    from preprocessing import prepare_series, read_price_csv

    s = prepare_series(read_price_csv(str(csv), cfg), cfg, symbol="CAL")
    assert s.calendar.shape == (len(s), 3)
    np.testing.assert_allclose(np.expm1(s.calendar[:, 2]), 1.0, rtol=1e-5)  # first kept bar has a real gap
    part = s.slice(slice(30, 90))
    np.testing.assert_array_equal(part.calendar, s.calendar[30:90])
    assert TransformerModel(_cfg(use_time_features=False)).use_time_features is False


# ---------------------------------------------------------------------------
# 5. Checkpoint v3, training steps, predict
# ---------------------------------------------------------------------------


def test_checkpoint_v3_round_trip_and_v2_rejected(tmp_path):
    csv = tmp_path / "AAA_1h.csv"
    _write_ohlcv(csv)
    cfg = _cfg(patch_len=2)
    tr, va, _ = train.load_multiscale_stock_data([str(csv)], config=cfg, preprocessed_dir=None)
    model = TransformerModel(cfg)
    ckpt = str(tmp_path / "m.pt")
    evaluate.save_checkpoint(model, cfg, ckpt, preprocessor=train.resolve_preprocessor(tr))
    payload = torch.load(ckpt, weights_only=False)
    assert payload["format_version"] == 3 and payload["symbol_vocab"] == ["AAA"]
    assert payload["model_flags"]["patch_len"] == 2 and payload["model_flags"]["use_time_features"] is True

    m2, cfg2, _ = evaluate.load_checkpoint(ckpt, device="cpu")
    assert cfg2.symbol_vocab == ["AAA"] and cfg2.patch_len == 2 and m2.symbol_embedding.num_embeddings == 2
    for k, v in model.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])
    r1 = evaluate.evaluate_model(model, va, cfg, print_report=False)
    r2 = evaluate.evaluate_model(m2, va, cfg2, print_report=False)
    assert r1["aggregate"]["mse"] == pytest.approx(r2["aggregate"]["mse"], rel=1e-9)

    out = predict.main(["--checkpoint", ckpt, "--data", str(csv), "--device", "cpu"])
    assert out["symbol_id"] == 1 and len(out["price_ratio"]) == 3

    payload["format_version"] = 2
    old = str(tmp_path / "v2.pt")
    torch.save(payload, old)
    with pytest.raises(ValueError, match="format_version=2.*Retrain"):
        evaluate.load_checkpoint(old, device="cpu")


@pytest.mark.parametrize("patch_len", [1, 3])
def test_tiny_train_with_dense_loss(tmp_path, patch_len):
    torch.manual_seed(0)
    csv = tmp_path / "AAA_1h.csv"
    _write_ohlcv(csv)
    cfg = _cfg(patch_len=patch_len, epoch=2, early_stopping_patience=0)
    loaders = train.load_multiscale_stock_data([str(csv)], config=cfg, preprocessed_dir=None)
    batch = next(iter(loaders[0]))
    assert batch["dense"]["price"].shape[1] == 12 // patch_len
    model = TransformerModel(cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model, train_hist, val_hist, history, _, info = train.train_model(model, *loaders, cfg)
    assert len(train_hist) == 2 and all(np.isfinite(train_hist)) and all(np.isfinite(val_hist))
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    for name in ("symbol_embedding.weight", "session_embedding.weight", "weekday_embedding.weight",
                 "gap_proj.weight", "output_signal.weight"):
        assert name in changed
    # thresholds / class weights still work on last-position outputs
    assert info["signal_threshold_selection"] is not None
    assert info["test_eval"]["n_samples"] == loaders[2].n_samples


def test_context_kwargs_respect_old_forward_signature():
    class Old(torch.nn.Module):
        def forward(self, x, freqs_cis=None, attention_mask=None):
            return x

    batch = {"symbol": torch.zeros(2, dtype=torch.long), "calendar": torch.zeros(2, 4, 3)}
    assert model_context_kwargs(Old(), batch, "cpu") == {}
    kw = model_context_kwargs(TransformerModel(_cfg()), batch, "cpu")
    assert set(kw) == {"symbol_ids", "calendar"}


def test_patch_len_must_divide_window():
    with pytest.raises(ValueError, match="patch_len"):
        _cfg(patch_len=5)
    assert math.isclose(_cfg(patch_len=4).window_size / 4, 3)
