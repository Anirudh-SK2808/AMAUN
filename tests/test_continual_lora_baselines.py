"""C7 (D-031): building blocks of the O-LoRA, InfLoRA and SAPT baselines, on hand-built tensors."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from amaun.adapters.delta import AdapterDelta, LayerDelta
from amaun.baselines.continual_lora import (
    Router,
    RoutedLoRALinear,
    combined_delta,
    design_down_projection,
    max_overlap,
    orthogonality_loss,
    pooled_prompt,
    sapt_reflect,
    update_basis,
)
from amaun.fusion.fused_module import FusedLoRALinear
from amaun.models.backbone import DUMMY_ARCHITECTURE, _DummyTokenizer


def _branch(seed: int, *, rank: int = 2, d_in: int = 8, d_out: int = 6, scaling: float = 2.0) -> AdapterDelta:
    g = torch.Generator().manual_seed(seed)
    return AdapterDelta(layers={k: LayerDelta(A=torch.randn(rank, d_in, generator=g), B=torch.randn(d_out, rank, generator=g),
                                              scaling=scaling) for k in ("l0", "l1")}, adapter_id=f"b{seed}")


def test_combined_delta_is_the_sum_of_every_branch():
    branches = [_branch(1), _branch(2, scaling=0.5), _branch(3)]
    combined = combined_delta(branches, "all")
    for key in ("l0", "l1"):
        expected = sum(b.layers[key].dense() for b in branches)
        assert torch.allclose(combined.layers[key].dense(), expected, atol=1e-5)
        assert combined.layers[key].rank == 6


def test_inflora_down_projection_is_orthogonal_to_the_old_subspace():
    g = torch.Generator().manual_seed(0)
    old_inputs = torch.randn(200, 16, generator=g) @ torch.randn(16, 16, generator=g)
    basis = update_basis(old_inputs, None, threshold=0.8, max_dims=12)
    assert 0 < basis.shape[1] <= 12
    assert torch.allclose(basis.T @ basis, torch.eye(basis.shape[1]), atol=1e-4)       # orthonormal
    new_inputs = torch.randn(200, 16, generator=g)
    a = design_down_projection(new_inputs, basis, rank=3)
    assert a.shape == (3, 16)
    assert float((a @ basis).abs().max()) < 1e-4                                        # orthogonal to old inputs


def test_gpm_basis_captures_the_energy_threshold():
    g = torch.Generator().manual_seed(1)
    h = torch.randn(300, 10, generator=g) * torch.tensor([10.0, 8, 6, 1, 1, 1, 0.1, 0.1, 0.1, 0.1])
    basis = update_basis(h, None, threshold=0.9, max_dims=10)
    captured = float((h @ basis).pow(2).sum() / h.pow(2).sum())
    assert captured >= 0.9 and basis.shape[1] <= 4
    grown = update_basis(h, basis, threshold=0.99, max_dims=10)
    assert grown.shape[1] >= basis.shape[1]


def test_olora_penalty_vanishes_for_orthogonal_branches_and_overlap_reports_it():
    base = nn.Linear(4, 3, bias=False)
    a_old = torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    a_new = torch.tensor([[0, 0, 1.0, 0], [0, 0, 0, 1.0]])
    b = torch.ones(3, 2)
    module = FusedLoRALinear(base, [LayerDelta(A=a_old, B=b, scaling=1.0), LayerDelta(A=a_new, B=b, scaling=1.0)],
                             parameterisation="free", trainable_component_indices=(1,), init_value=1.0)

    class _State:
        modules = {"l": module}

    assert float(orthogonality_loss(_State(), last=1)) == 0.0
    with torch.no_grad():
        module.component_A(1)[0, 0] = 1.0
    assert float(orthogonality_loss(_State(), last=1)) > 0.0
    old = AdapterDelta(layers={"l": LayerDelta(A=a_old, B=b, scaling=1.0)}, adapter_id="o")
    new = AdapterDelta(layers={"l": LayerDelta(A=a_new, B=b, scaling=1.0)}, adapter_id="n")
    assert max_overlap([old], new) == 0.0


def test_sapt_router_mixes_blocks_per_example():
    router = Router(hidden=4, key_dim=3, seed=0)
    router.add_task(seed=1)
    router.add_task(seed=2)
    pooled = torch.randn(5, 4)
    weights = router.weights_for(pooled)
    assert weights.shape == (5, 2) and torch.allclose(weights.sum(-1), torch.ones(5), atol=1e-6)

    base = nn.Linear(4, 3, bias=False)
    blocks = [LayerDelta(A=torch.randn(2, 4), B=torch.randn(3, 2), scaling=1.0) for _ in range(2)]
    routed = RoutedLoRALinear(base, blocks, router)
    x = torch.randn(5, 7, 4)
    router.current = weights
    out = routed(x)
    for i in range(5):
        expected = base(x[i]) + sum(weights[i, k] * (x[i] @ (blocks[k].B @ blocks[k].A).T) for k in range(2))
        assert torch.allclose(out[i], expected, atol=1e-5)


def test_routed_module_with_one_hot_weights_selects_one_block():
    router = Router(hidden=4, key_dim=3, seed=0)
    router.add_task(seed=1)
    router.add_task(seed=2)
    base = nn.Linear(4, 3, bias=False)
    blocks = [LayerDelta(A=torch.randn(2, 4), B=torch.randn(3, 2), scaling=1.0) for _ in range(2)]
    routed = RoutedLoRALinear(base, blocks, router)
    x = torch.randn(1, 3, 4)
    router.current = torch.tensor([[0.0, 1.0]])
    assert torch.allclose(routed(x)[0], base(x[0]) + x[0] @ (blocks[1].B @ blocks[1].A).T, atol=1e-5)


def test_sapt_reflection_runs_several_steps_under_the_input_grad_hook():
    # Regression (dummy Study 2 on the VM, 2026-12-16): the trainers' enable_input_require_grads
    # hook marks the embedding output as requiring grad even under no_grad, so the pooled prompt
    # carried a graph and the second reflection step backpropagated through freed tensors.
    embedding = nn.Embedding(DUMMY_ARCHITECTURE["vocab_size"], 4)
    embedding.weight.requires_grad_(False)
    embedding.register_forward_hook(lambda module, inputs, output: output.requires_grad_(True))
    ids = torch.randint(3, 200, (3, 6))
    assert not pooled_prompt(embedding, ids, torch.ones_like(ids)).requires_grad

    router = Router(hidden=4, key_dim=3, seed=0)
    for seed in (1, 2, 3):
        router.add_task(seed=seed)
    study = SimpleNamespace(backbone=SimpleNamespace(tokenizer=_DummyTokenizer(vocab_size=DUMMY_ARCHITECTURE["vocab_size"]),
                                                     device="cpu"))
    routed = SimpleNamespace(router=router, embedding=embedding)
    memory = {"t0": {"texts": ["alpha beta", "gamma delta epsilon"], "weights": torch.tensor([[0.7, 0.3], [0.2, 0.8]])}}
    query_before = router.query.detach().clone()
    loss = sapt_reflect(study, routed, memory, {"reflection_steps": 3, "reflection_lr": 0.05})
    assert loss >= 0.0
    assert not torch.equal(router.query.detach(), query_before)          # the router did learn
