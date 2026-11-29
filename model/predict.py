"""Predict from the latest window of a chart CSV with a saved checkpoint.

Uses exactly the same preprocessing as training/evaluation (``preprocessing.prepare_series``
+ the checkpoint's train-fitted ``Preprocessor``); nothing is refit on the input data.

    python model/predict.py --checkpoint checkpoints/model.pt --data data/AAPL_1h_....csv
    # + volatility forecast and recommended exposure from the risk layer (model/risk.py; no orders):
    python model/predict.py --checkpoint ... --data ... --risk-model checkpoints/risk --risk-symbol AAPL
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from evaluate import apply_signal_thresholds, load_checkpoint
from model import precompute_freqs_cis
from preprocessing import prepare_series, read_price_csv, symbol_index


def predict_latest(model, config, preprocessor, df: pd.DataFrame, symbol: str = "symbol") -> Dict[str, Any]:
    """Predict for the window ending at the last row of ``df`` (raw OHLCV frame)."""
    series = prepare_series(df, config, symbol=symbol)
    if len(series) < config.window_size:
        raise ValueError(
            f"{symbol}: only {len(series)} usable rows after warm-up, need window_size={config.window_size}"
        )
    x = preprocessor.transform_features(series.features[-config.window_size:])
    h = torch.from_numpy(x).unsqueeze(0).to(config.device)
    # same model context as training: symbol vocab id (unknown -> UNK 0) + calendar features
    sym_id = symbol_index(getattr(config, "symbol_vocab", None), symbol)
    symbol_ids = torch.tensor([sym_id], dtype=torch.long, device=config.device)
    calendar = torch.from_numpy(series.calendar[-config.window_size:].astype(np.float32)).unsqueeze(0).to(config.device)
    freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=config.device)
    model.eval()
    with torch.no_grad():
        out_price, out_signal, out_change = model([h], freqs_cis=freqs_cis, symbol_ids=symbol_ids,
                                                  calendar=calendar)
    log_ret = preprocessor.denormalize_price(out_price[0].cpu().numpy().astype(np.float64))
    change_log = float(preprocessor.denormalize_change(float(out_change.reshape(-1)[0])))
    probs = torch.softmax(out_signal[0].float(), dim=-1).cpu().numpy()
    # same signal rule as evaluation: thresholds chosen on val at training time (None = argmax)
    thresholds = getattr(config, "signal_thresholds", None)
    signal = int(apply_signal_thresholds(probs[None, :], thresholds)[0])
    last_close = float(series.close[-1])
    return {
        "symbol": symbol,
        "last_timestamp": pd.Timestamp(series.timestamps[-1], unit="s").isoformat(),
        "last_close": last_close,
        "symbol_id": sym_id,  # 0 = UNK (symbol not in the training vocab)
        "offsets": list(config.future_offset),
        "log_return": log_ret.tolist(),
        "price_ratio": np.exp(log_ret).tolist(),
        "predicted_close": (last_close * np.exp(log_ret)).tolist(),
        "signal": signal,
        "signal_argmax": int(np.argmax(probs)) - 1,
        "signal_thresholds": thresholds,
        "signal_probs": {"sell": float(probs[0]), "hold": float(probs[1]), "buy": float(probs[2])},
        "tb_return": float(np.exp(change_log)),
    }


def risk_section(model_dir: str, symbol: str, data_dir: Optional[str] = None) -> Dict[str, Any]:
    """Latest vol forecast + recommended exposure for ``symbol`` from the risk layer (see model/risk.py)."""
    import os
    import risk
    fc = risk.VolForecaster.load(os.path.join(model_dir, "forecaster.pkl"))
    pp = os.path.join(model_dir, "policy.json")
    pol = risk.OverlayConfig.from_dict(json.load(open(pp))) if os.path.exists(pp) else risk.DEFAULT_POLICY
    return risk.predict_latest(fc, pol, symbol, risk.load_bars(symbol, data_dir or risk.DEFAULT_DATA_DIR))


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Predict from the latest window of a chart CSV.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--risk-model", default=None, help="risk layer dir from `python -m model.risk fit`")
    parser.add_argument("--risk-symbol", default=None, help="symbol for the risk layer (reads its Alpaca 1h cache)")
    parser.add_argument("--risk-data-dir", default=None)
    args = parser.parse_args(argv)
    model, config, preprocessor = load_checkpoint(args.checkpoint, device=args.device)
    result = predict_latest(model, config, preprocessor, read_price_csv(args.data, config), symbol=args.data)
    if args.risk_model:
        result["risk"] = risk_section(args.risk_model, args.risk_symbol, args.risk_data_dir)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
