import os
import sys

import pytest
import torch

# model/train.py does `from model import ...`, i.e. it expects model/ on sys.path.
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from model import ModelConfig  # noqa: E402


@pytest.fixture
def tiny_config():
    torch.manual_seed(0)
    return ModelConfig(
        window_size=16,
        dim_model=32,
        dim_ff=64,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        batch_size=4,
        epoch=1,
        future_offset=[1, 3, 5],
        device="cpu",
        metrics_log_path=None,
    )
