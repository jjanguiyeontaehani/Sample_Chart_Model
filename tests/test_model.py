import torch

from model import TransformerModel


def make_input(config, batch=4):
    h = torch.rand(batch, config.window_size, config.input_size) + 0.5
    d = torch.empty(batch, 0, config.input_size)  # daily data unused (daily_paths=None)
    return [h, d]


def test_forward_shape(tiny_config):
    model = TransformerModel(tiny_config).eval()
    out = model(make_input(tiny_config))
    assert out.shape == (4, max(tiny_config.future_offset))
    assert torch.isfinite(out).all()
    assert (out >= 0.3).all() and (out <= 2.0).all()


def test_layers_are_independent(tiny_config):
    model = TransformerModel(tiny_config)
    assert len(model.layers) == tiny_config.num_layers
    ptrs = {layer.attention.qkv_proj.weight.data_ptr() for layer in model.layers}
    assert len(ptrs) == tiny_config.num_layers, "layers share weights"

    keys = model.state_dict().keys()
    assert any(k.startswith("layers.1.") for k in keys)
    assert not any(k.startswith("layer.") for k in keys)


def test_output_depends_on_time_order(tiny_config):
    """With RoPE along time, permuting the window must change the prediction."""
    model = TransformerModel(tiny_config).eval()
    h, d = make_input(tiny_config, batch=1)
    perm = torch.randperm(tiny_config.window_size - 1)  # keep the last bar fixed
    h_perm = torch.cat([h[:, perm], h[:, -1:]], dim=1)
    with torch.no_grad():
        assert not torch.allclose(model([h, d]), model([h_perm, d]), atol=1e-6)
