"""Tests for generalized composable route-sufficient autograd across all model families."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import tikitorch as tt
from tikitorch import functional as F
from tikitorch.autodiff import (
    decode_route,
    decode_signed_route,
    encode_route,
    encode_signed_route,
    get_route_storage,
    measure_saved_tensors,
    morphssm_forward_tape,
    morphssm_vjp,
    record_routes,
    route_storage,
)


# ---------------------------------------------------------------------------
# Route storage encode/decode round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["compact", "packed", "int64"])
@pytest.mark.parametrize("cardinality", [1, 2, 7, 16, 128, 256, 512, 4096])
def test_encode_decode_route_roundtrip(mode, cardinality):
    torch.manual_seed(cardinality)
    route = torch.randint(0, cardinality, (3, 11))
    stored = encode_route(route, cardinality, mode)
    decoded = decode_route(stored, cardinality, tuple(route.shape), mode)
    assert torch.equal(decoded, route)
    if mode == "compact":
        expected_dtype = torch.uint8 if cardinality <= 256 else torch.int16
        assert stored.dtype == expected_dtype
    elif mode == "packed":
        assert stored.dtype == torch.uint8


@pytest.mark.parametrize("mode", ["compact", "packed", "int64"])
def test_encode_decode_signed_route_roundtrip(mode):
    shifts = torch.tensor([[-8, -1, 0, 1, 8], [-5, 3, -2, 7, 0]], dtype=torch.int64)
    stored = encode_signed_route(shifts, -8, 8, mode)
    decoded = decode_signed_route(stored, -8, 8, tuple(shifts.shape), mode)
    assert torch.equal(decoded, shifts)


def test_route_storage_context_restores_previous_mode():
    before = get_route_storage()
    with route_storage("packed"):
        assert get_route_storage() == "packed"
        with route_storage("int64"):
            assert get_route_storage() == "int64"
        assert get_route_storage() == "packed"
    assert get_route_storage() == before
    with pytest.raises(ValueError, match="route storage mode"):
        with route_storage("invalid"):  # type: ignore[arg-type]
            pass


# ---------------------------------------------------------------------------
# Finite-difference gradchecks on all new route-sufficient autograd ops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["compact", "packed", "int64"])
def test_tropical_topk_gradcheck(mode):
    torch.manual_seed(0)
    x = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, dtype=torch.float64, requires_grad=True)
    with route_storage(mode):
        assert torch.autograd.gradcheck(
            lambda x_, w_, b_: F.tropical_topk(x_, w_, b_, 3),
            (x, w, b),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


@pytest.mark.parametrize("mode", ["compact", "packed"])
@pytest.mark.parametrize("conv_mode", ["dilation", "erosion"])
@pytest.mark.parametrize("group_size", [1, 2])
def test_depthwise_morph_conv1d_gradcheck(mode, conv_mode, group_size):
    torch.manual_seed(10 + group_size)
    B, C, L, K, d = 2, 4, 7, 3, 2
    x = torch.randn(B, C, L, dtype=torch.float64, requires_grad=True)
    w_shape = (C, K) if group_size == 1 else (C // group_size, group_size * K)
    w = torch.randn(*w_shape, dtype=torch.float64, requires_grad=True)
    b = torch.randn(C, dtype=torch.float64, requires_grad=True)
    with route_storage(mode):
        assert torch.autograd.gradcheck(
            lambda x_, w_, b_: F.depthwise_morph_conv1d(
                x_, w_, b_, dilation=d, mode=conv_mode, group_size=group_size
            ),
            (x, w, b),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


@pytest.mark.parametrize("mode", ["compact", "packed", "int64"])
def test_tropical_norms_match_reference_gradients(mode):
    torch.manual_seed(3)
    x_base = torch.randn(2, 5, 8, dtype=torch.float64) * 1.7 + 0.3
    b_base = torch.randn(8, dtype=torch.float64)
    g = torch.randn_like(x_base)

    # LayerNorm reference (straight-through shift)
    x_ref = x_base.clone().requires_grad_(True)
    b_ref = b_base.clone().requires_grad_(True)
    c = x_ref - x_ref.mean(dim=-1, keepdim=True)
    with torch.no_grad():
        scale = c.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        factor = torch.exp2(-torch.round(torch.log2(scale)).clamp(-8.0, 8.0))
    y_ref = c * factor + b_ref
    y_ref.backward(g)

    x_t = x_base.clone().requires_grad_(True)
    b_t = b_base.clone().requires_grad_(True)
    with route_storage(mode):
        y_t = F.tropical_layer_norm(x_t, b_t, 1e-5)
        y_t.backward(g)

    assert torch.allclose(y_t, y_ref, atol=1e-12, rtol=1e-12)
    assert torch.allclose(x_t.grad, x_ref.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(b_t.grad, b_ref.grad, atol=1e-12, rtol=1e-12)

    # RMSNorm reference
    x_rref = x_base.clone().requires_grad_(True)
    with torch.no_grad():
        rscale = x_rref.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        rfactor = torch.exp2(-torch.round(torch.log2(rscale)).clamp(-8.0, 8.0))
    yr_ref = x_rref * rfactor
    yr_ref.backward(g)

    x_rt = x_base.clone().requires_grad_(True)
    with route_storage(mode):
        yr_t = F.tropical_rms_norm(x_rt, None, 1e-5)
        yr_t.backward(g)

    assert torch.allclose(yr_t, yr_ref, atol=1e-12, rtol=1e-12)
    assert torch.allclose(x_rt.grad, x_rref.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("mode", ["compact", "packed", "int64"])
def test_pooling_and_activations_gradcheck(mode):
    torch.manual_seed(7)
    x = torch.randn(2, 3, 6, 6, dtype=torch.float64, requires_grad=True)
    # Perturb away from exact 0 for smooth finite differences
    x_act = (torch.randn(4, 8, dtype=torch.float64).sign() * (0.2 + torch.rand(4, 8, dtype=torch.float64))).requires_grad_(True)
    with route_storage(mode):
        assert torch.autograd.gradcheck(lambda t: F.tropical_max_pool2d(t, 2, 2, 0), (x,), eps=1e-6)
        assert torch.autograd.gradcheck(lambda t: F.tropical_adaptive_max_pool2d(t, (2, 2)), (x,), eps=1e-6)
        assert torch.autograd.gradcheck(F.tropical_global_max_pool, (x,), eps=1e-6)
        assert torch.autograd.gradcheck(F.tropical_relu, (x_act,), eps=1e-6)
        assert torch.autograd.gradcheck(lambda t: F.tropical_leaky_relu(t, 3), (x_act,), eps=1e-6)
        assert torch.autograd.gradcheck(lambda t: F.tropical_hardtanh(t, -0.5, 0.5), (x_act,), eps=1e-6)


# ---------------------------------------------------------------------------
# Multi-architecture parity, zero float-activation retention, & RouteRecorder
# ---------------------------------------------------------------------------


def _build_models():
    torch.manual_seed(42)
    morph = tt.models.MorphSSM(
        d_model=32, n_layers=2, kernel_size=5, vocab_size=24,
        task_type="lm", dropout=0.0, tau=0.0, use_soft=False,
    )
    morph.set_tau(0)

    mlp = tt.models.TropicalMLP(
        d_model=32, n_layers=3, input_dim=16, num_classes=6,
        use_softmin=False, dropout=0.0,
    )
    mlp.set_tau(0)

    cnn = tt.models.TropicalCNN(
        in_channels=1, num_classes=6, channels=(8, 16),
    )
    cnn.set_tau(0)

    xformer = tt.models.TropicalTransformer(
        d_model=32, n_heads=2, n_layers=2, d_ff=64,
        dropout=0.0, tau=0.0, task_type="lm", vocab_size=20,
    )
    xformer.set_tau(0)

    # Custom residual DAG with shared parameters
    class SharedResidualDAG(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = tt.nn.TropicalDilation(16, 16, use_softmax=False, tau=0.0)
            self.norm = tt.nn.TropicalLayerNorm(16)
            self.down = tt.nn.TropicalLinear(16, 8, use_softmin=False, tau=0.0)

        def forward(self, x):
            h = self.norm(x + self.shared(x))
            h = self.norm(h + self.shared(h))  # shared parameter reuse
            return self.down(F.tropical_relu(h))

    dag = SharedResidualDAG()

    return [
        ("MorphSSM", morph, torch.randint(0, 24, (2, 16))),
        ("TropicalMLP", mlp, torch.rand(4, 16)),
        ("TropicalCNN", cnn, torch.rand(2, 1, 16, 16)),
        ("TropicalTransformer", xformer, torch.randint(0, 20, (2, 12))),
        ("SharedResidualDAG", dag, torch.randn(4, 16)),
    ]


@pytest.mark.parametrize("name,model,x", _build_models())
def test_zero_float_activations_and_exact_mode_parity(name, model, x):
    grads_by_mode = {}
    bytes_by_mode = {}
    outputs_by_mode = {}

    for mode in ("int64", "compact", "packed"):
        model.zero_grad(set_to_none=True)
        with route_storage(mode), measure_saved_tensors(model) as stats:
            out = model(x)
            out.sum().backward()
        assert stats["float_activation_bytes"] == 0, f"{name} leaked float activations in {mode}: {stats}"
        outputs_by_mode[mode] = out.detach().clone()
        bytes_by_mode[mode] = stats["route_bytes"]
        grads_by_mode[mode] = {
            k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None
        }

    # Exact parity across all three storage modes
    for mode in ("compact", "packed"):
        assert torch.equal(outputs_by_mode[mode], outputs_by_mode["int64"])
        assert set(grads_by_mode[mode]) == set(grads_by_mode["int64"])
        for pname, ref_g in grads_by_mode["int64"].items():
            assert torch.allclose(grads_by_mode[mode][pname], ref_g, atol=1e-6, rtol=1e-6), (
                f"{name}.{pname} mismatch in {mode}"
            )

    # Strict memory hierarchy: packed <= compact < int64
    assert bytes_by_mode["packed"] <= bytes_by_mode["compact"] < bytes_by_mode["int64"]


def test_morphssm_composable_autograd_matches_explicit_tape_vjp():
    torch.manual_seed(99)
    model = tt.models.MorphSSM(
        d_model=32, n_layers=2, kernel_size=5, vocab_size=16,
        task_type="lm", dropout=0.0, tau=0.0, use_soft=False,
    )
    model.set_tau(0)
    ids = torch.randint(0, 16, (2, 12))
    cotangent = torch.randn(2, 12, 16)

    logits_tape, tape = morphssm_forward_tape(model, ids, packed=True)
    grads_tape = morphssm_vjp(tape, model, cotangent)

    model.zero_grad(set_to_none=True)
    with record_routes("packed") as recorder:
        logits_auto = model(ids)
        logits_auto.backward(cotangent)

    assert torch.allclose(logits_auto, logits_tape, atol=1e-6, rtol=1e-6)
    for name, ref_g in grads_tape.items():
        actual_g = dict(model.named_parameters())[name].grad
        assert actual_g is not None
        assert torch.allclose(actual_g, ref_g, atol=1e-5, rtol=1e-5), f"mismatch on {name}"

    summary = recorder.summary()
    assert summary["num_fields"] > 0
    assert summary["total_stored_bytes"] > 0
    dtape = recorder.to_device_tape()
    ptape = recorder.to_portable_tape()
    assert len(dtape) == len(ptape) == len(recorder)


def test_compact_route_autograd_passes_strict_training_closure():
    torch.manual_seed(0)
    model = tt.models.MorphSSM(
        d_model=32, n_layers=1, kernel_size=3, dropout=0.0, tau=0.0,
        use_soft=False, tropical_proj=True, task_type="classification",
        input_dim=1, num_classes=8,
    )
    opt = tt.optim.PureTropicalSGD(model.parameters())
    loss_fn = tt.nn.TropicalPerceptronLoss()
    x = torch.rand(4, 32, 1)
    y = torch.randint(0, 8, (4,))
    with route_storage("compact"):
        report = tt.closure_report(model, x, y, loss_fn, opt)
    assert report["training_closed"], report
