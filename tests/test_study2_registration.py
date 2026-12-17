"""D-034: the reduced Study 2 as registered -- seeds per backbone, orders limited by seed and
backbone, baselines per order, the stream policies and the gate draws."""

from __future__ import annotations

from pathlib import Path

import pytest

from amaun.config import load_config, resolve
from amaun.continual.study2 import StreamOrder, Study2Config
from amaun.errors import PreconditionError

ROOT = Path(__file__).resolve().parents[1]
QWEN, GEMMA, MINISTRAL = "qwen2.5-1.5b-instruct", "gemma-4-e4b-it", "ministral-3-8b-instruct"


@pytest.fixture(scope="module")
def registered() -> Study2Config:
    cfg = resolve(load_config(ROOT / "configs/experiments/study2.yaml", config_root=ROOT / "configs"),
                  run_mode="actual", device="cpu")
    return Study2Config.from_config(cfg.section("study2")), cfg


def test_study2_config_registers_the_d034_cuts(registered):
    s2, cfg = registered
    assert s2.seeds_by_backbone == {QWEN: [1234, 2345, 3456], GEMMA: [1234], MINISTRAL: [1234]}
    assert s2.federated_seeds == [1234]
    assert s2.stream_policies == ["amaun_v2", "amaun", "always_separate", "compress_val"]
    assert cfg.section("full_study")["reuse_gate_draws"] == 10
    orders = {o.name: o for o in s2.orders}
    assert orders["random"].backbones is None and orders["random"].baselines
    for name in ("related_first", "unrelated_first"):
        assert orders[name].seeds == [1234] and orders[name].backbones == [QWEN] and not orders[name].baselines
    assert cfg.get("experiment.seeds") == [1234, 2345, 3456]      # D-012 precondition still holds
    assert cfg.get("training.gradient_checkpointing") is True and cfg.get("training.batch_size") == 16
    assert cfg.get("training.output_loss_chunk") == 1024                 # D-034 memory rule


@pytest.mark.parametrize("backbone,seed,runs", [
    (QWEN, 1234, ["random", "related_first", "unrelated_first"]),
    (QWEN, 2345, ["random"]),
    (GEMMA, 1234, ["random"]),
    (MINISTRAL, 1234, ["random"]),
])
def test_orders_per_backbone_and_seed(registered, backbone, seed, runs):
    s2, _ = registered
    assert [o.name for o in s2.orders if o.applies_to(seed=seed, backbone=backbone)] == runs


def test_unregistered_seeds_refuse_to_start(registered):
    s2, _ = registered
    s2.check_seed(QWEN, 3456)
    s2.check_seed("dummy-qwen2", 9999)                       # not in the map: not limited
    with pytest.raises(PreconditionError, match="not registered for backbone 'gemma-4-e4b-it'"):
        s2.check_seed(GEMMA, 2345)
    s2.check_federated_seed(1234)
    with pytest.raises(PreconditionError, match="federated phase is registered for seeds"):
        s2.check_federated_seed(2345)


def test_order_keys_default_to_every_seed_backbone_and_baselines():
    order = StreamOrder.from_config({"name": "random", "kind": "random"})
    assert order.applies_to(seed=1, backbone="any") and order.baselines
    limited = StreamOrder.from_config({"name": "r", "kind": "related_first", "backbones": ["a"], "baselines": False})
    assert not limited.applies_to(seed=1, backbone="b") and limited.applies_to(seed=1, backbone="a")
    assert Study2Config.from_config({}).seeds_by_backbone == {} and Study2Config.from_config({}).federated_seeds is None
