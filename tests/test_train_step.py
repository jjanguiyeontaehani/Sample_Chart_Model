import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

import train
from model import TransformerModel


def make_batches(config, n_batches=3, batch_size=4):
    n_out = len(config.future_offset)
    batches = []
    signals_cycle = [-1.0, 0.0, 1.0]
    for b in range(n_batches):
        items = [
            (
                torch.rand(config.window_size, config.input_size) + 0.5,
                torch.empty(0, config.input_size),
                torch.randn(n_out),  # normalized log-return targets
                torch.tensor([signals_cycle[(b * batch_size + k) % 3]], dtype=torch.float32),
                torch.randn(1),
            )
            for k in range(batch_size)
        ]
        batches.append(train.collate_fn_global(items, config))
    return batches


def test_train_model_steps_once_per_batch_and_updates_params(tiny_config):
    model = TransformerModel(tiny_config)
    model.train()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    batches = make_batches(tiny_config, n_batches=3)

    steps = []
    handle = register_optimizer_step_post_hook(
        lambda opt, args, kwargs: steps.append(1)
    )
    try:
        train.train_model(model, batches, batches[:1], batches[:1], tiny_config, writer=None)
    finally:
        handle.remove()

    assert len(steps) == len(batches) * tiny_config.epoch, "optimizer.step must run once per batch"
    changed = [n for n, p in model.named_parameters() if not torch.equal(p, before[n])]
    assert len(changed) == len(before), f"unchanged params: {set(before) - set(changed)}"
