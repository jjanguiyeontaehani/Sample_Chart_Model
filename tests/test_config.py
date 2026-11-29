import dataclasses
import json

import pytest

from model import ModelConfig, load_config


def test_default_toml_matches_dataclass_defaults():
    cfg = load_config("configs/default.toml")
    ref = ModelConfig()
    for f in dataclasses.fields(ModelConfig):
        if f.name in ("device",):  # code default depends on cuda availability
            continue
        assert getattr(cfg, f.name) == getattr(ref, f.name), f.name


def test_default_toml_documents_every_field():
    text = open("configs/default.toml", encoding="utf-8").read()
    skipped = {"input_size"}  # derived
    for f in dataclasses.fields(ModelConfig):
        if f.name not in skipped:
            assert f.name in text, f"{f.name} missing from configs/default.toml"


def test_overrides_and_json_and_typo_guard(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"epoch": 3, "split_ratios": [0.6, 0.2, 0.2], "device": "cpu"}))
    cfg = load_config(p, {"epoch": 5})
    assert cfg.epoch == 5 and cfg.split_ratios == (0.6, 0.2, 0.2) and cfg.device == "cpu"
    with pytest.raises(ValueError, match="unknown config field"):
        load_config(None, {"epochs": 1})
    with pytest.raises(ValueError, match="toml or .json"):
        load_config("x.yaml")


def test_train_cli_override_priority(tmp_path):
    import train
    p = tmp_path / "c.toml"
    p.write_text('epoch = 7\nbatch_size = 8\n')
    args = train.parse_args(["--data", "a.csv", "--config", str(p), "--set", "epoch=9",
                             "--set", "future_offset=[1,2]", "--set", "device=cpu", "--seed", "1"])
    cfg = train.config_from_args(args)
    assert (cfg.epoch, cfg.batch_size, cfg.future_offset, cfg.device, cfg.seed) == (9, 8, [1, 2], "cpu", 1)
