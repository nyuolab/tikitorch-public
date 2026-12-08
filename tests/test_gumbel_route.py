"""Tests for stateless Philox Gumbel-Route (Perturb-and-Route) tropical autodiff.

Verifies:
1. Bit/tolerance-exact Philox-4x32-10 parity between C++17 native CPU kernels,
   the pure-PyTorch reference path, and (when available) Triton CUDA kernels.
2. Exact forward expectation (soft-tropical log-sum-exp, zero Euler-Mascheroni bias)
   and forward variance ((pi^2 / 6) * tau^2) across max-plus and min-plus layers.
3. Unbiased pathwise VJP estimator for both input and weight gradients, exact
   closed-form Frobenius variance sum_{a,j} q_{a,j}^2 (1 - ||p_{a,j}(tau)||_2^2),
   and vanishing variance as tau -> 0.
4. Zero floating-point activation bytes (and identical route byte footprint to tau=0)
   across MorphSSM, TropicalMLP, TropicalCNN, TropicalTransformer, and TropicalTopK.
5. GumbelRouteScheduler annealing, per-layer seed independence, determinism, and
   clean context-manager restoration on error.
"""

from __future__ import annotations

import math

import pytest
import torch

import tikitorch as tt
from tikitorch import functional as F
from tikitorch.autodiff import (
    GumbelRouteScheduler,
    get_gumbel_tau,
    gumbel_route,
    measure_saved_tensors,
    route_storage,
)
from tikitorch.backend import cpp_backend, triton_backend

requires_cpp = pytest.mark.skipif(
    not cpp_backend.cpp_available(), reason="C++17 compiler unavailable"
)
requires_triton = pytest.mark.skipif(
    not triton_backend.triton_available(), reason="CUDA + Triton unavailable"
)


# ---------------------------------------------------------------------------
# 1. Cross-backend Philox-4x32-10 exact parity
# ---------------------------------------------------------------------------


@requires_cpp
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("hard_value", [False, True])
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.float64, 1e-12)])
def test_cpp_vs_reference_philox_linear_parity(monkeypatch, largest, hard_value, dtype, atol):
    g = torch.Generator().manual_seed(123)
    # Non-multiples of 4 stress quad tail handling and tile boundaries.
    x1 = torch.randn(7, 19, generator=g, dtype=dtype, requires_grad=True)
    w1 = torch.randn(11, 19, generator=g, dtype=dtype, requires_grad=True)
    q = torch.randn(7, 11, generator=g, dtype=dtype)

    fn = F.tropical_dilation if largest else F.tropical_linear

    # Native C++17 path
    monkeypatch.delenv("TIKITORCH_NO_CPP", raising=False)
    with route_storage("packed"), gumbel_route(tau=0.75, seed=987654321, hard_value=hard_value):
        y_cpp = fn(x1, w1)
    y_cpp.backward(q)

    # Pure-PyTorch tiled Philox reference path
    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    monkeypatch.setenv("TIKITORCH_NO_CPP", "1")
    with route_storage("packed"), gumbel_route(tau=0.75, seed=987654321, hard_value=hard_value):
        y_ref = fn(x2, w2)
    y_ref.backward(q)

    torch.testing.assert_close(y_cpp, y_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(x1.grad, x2.grad, atol=atol, rtol=atol)
    torch.testing.assert_close(w1.grad, w2.grad, atol=atol, rtol=atol)


def test_hard_value_straight_through_shares_exact_vjp_with_noisy_gumbel():
    """hard_value=True outputs exact unperturbed s_{r} while keeping the identical VJP."""
    g = torch.Generator().manual_seed(321)
    x_n = torch.randn(6, 17, generator=g, dtype=torch.float64, requires_grad=True)
    w_n = torch.randn(9, 17, generator=g, dtype=torch.float64, requires_grad=True)
    q = torch.randn(6, 9, generator=g, dtype=torch.float64)

    x_h = x_n.detach().clone().requires_grad_(True)
    w_h = w_n.detach().clone().requires_grad_(True)

    with gumbel_route(tau=0.9, seed=77777, hard_value=False):
        y_noisy = F.tropical_dilation(x_n, w_n)
    y_noisy.backward(q)

    with gumbel_route(tau=0.9, seed=77777, hard_value=True):
        y_clean = F.tropical_dilation(x_h, w_h)
    y_clean.backward(q)

    # Forward values differ (clean has zero Gumbel offset), and every clean output equals
    # an exact unperturbed candidate sum x[a, i] + w[j, i].
    assert not torch.allclose(y_noisy, y_clean)
    all_cands = x_h.detach()[:, None, :] + w_h.detach()[None, :, :]
    min_dist = (all_cands - y_clean.detach().unsqueeze(-1)).abs().amin(dim=-1)
    assert min_dist.max().item() < 1e-12

    # Local VJPs match bit-identically because d(tau * eps)/d(x, w) == 0!
    torch.testing.assert_close(x_n.grad, x_h.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(w_n.grad, w_h.grad, atol=0.0, rtol=0.0)


@requires_cpp
@pytest.mark.parametrize("conv_mode", ["dilation", "erosion"])
@pytest.mark.parametrize("hard_value", [False, True])
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.float64, 1e-12)])
def test_cpp_vs_reference_philox_morph_conv1d_parity(monkeypatch, conv_mode, hard_value, dtype, atol):
    g = torch.Generator().manual_seed(456)
    x1 = torch.randn(3, 9, 23, generator=g, dtype=dtype, requires_grad=True)
    w1 = torch.randn(9, 7, generator=g, dtype=dtype, requires_grad=True)
    b1 = torch.randn(9, generator=g, dtype=dtype, requires_grad=True)
    q = torch.randn(3, 9, 23, generator=g, dtype=dtype)

    monkeypatch.delenv("TIKITORCH_NO_CPP", raising=False)
    with route_storage("compact"), gumbel_route(tau=0.6, seed=20261208, hard_value=hard_value):
        y_cpp = F.depthwise_morph_conv1d(x1, w1, b1, dilation=2, mode=conv_mode)
    y_cpp.backward(q)

    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)
    monkeypatch.setenv("TIKITORCH_NO_CPP", "1")
    with route_storage("compact"), gumbel_route(tau=0.6, seed=20261208, hard_value=hard_value):
        y_ref = F.depthwise_morph_conv1d(x2, w2, b2, dilation=2, mode=conv_mode)
    y_ref.backward(q)

    torch.testing.assert_close(y_cpp, y_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(x1.grad, x2.grad, atol=atol, rtol=atol)
    torch.testing.assert_close(w1.grad, w2.grad, atol=atol, rtol=atol)
    torch.testing.assert_close(b1.grad, b2.grad, atol=atol, rtol=atol)


@requires_triton
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("hard_value", [False, True])
def test_triton_vs_reference_philox_linear_parity(largest, hard_value):
    g = torch.Generator().manual_seed(789)
    x = torch.randn(13, 37, generator=g, dtype=torch.float32).cuda()
    w = torch.randn(17, 37, generator=g, dtype=torch.float32).cuda()
    y_tri, r_tri = triton_backend.triton_tropical_linear_forward(
        x, w, largest=largest, route_dtype=torch.int32,
        gumbel_tau=0.8, gumbel_seed=424242, gumbel_hard_value=hard_value,
    )
    y_ref, r_ref = F._hard_tropical_linear_forward(
        x.cpu(), w.cpu(), largest=largest,
        gumbel_tau=0.8, gumbel_seed=424242, gumbel_hard_value=hard_value,
    )
    torch.testing.assert_close(y_tri.cpu(), y_ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(r_tri.cpu().to(torch.int64), r_ref.to(torch.int64))


# ---------------------------------------------------------------------------
# 2. Proposition verification: Forward unbiasedness & variance (pi^2 / 6) * tau^2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("tau", [0.4, 0.9])
def test_forward_expectation_and_variance_match_gumbel_max_proposition(largest, tau):
    g = torch.Generator().manual_seed(2026)
    x = torch.randn(4, 12, generator=g, dtype=torch.float64)
    w = torch.randn(5, 12, generator=g, dtype=torch.float64)

    # Analytical soft-tropical target and theoretical Gumbel variance
    scores = x[:, None, :] + w[None, :, :]  # (4, 5, 12)
    if largest:
        target_mean = F.tropical_softmax(scores, tau=tau, dim=-1)
        fn = F.tropical_dilation
    else:
        target_mean = F.tropical_softmin(scores, tau=tau, dim=-1)
        fn = F.tropical_linear
    target_var = (math.pi ** 2 / 6.0) * (tau ** 2)

    # Batch 4,096 independent Monte-Carlo draws by stacking B*M rows into one call!
    n_mc = 4096
    x_rep = x.repeat(n_mc, 1)  # (4 * n_mc, 12) — distinct row counters -> independent Philox draws
    with torch.no_grad(), gumbel_route(tau=tau, seed=314159):
        samples = fn(x_rep, w).reshape(n_mc, 4, 5)

    emp_mean = samples.mean(dim=0)
    emp_var = samples.var(dim=0, unbiased=True)

    # Standard error of the mean is sqrt(target_var / n_mc) ~= 0.02 * tau
    se = math.sqrt(target_var / n_mc)
    assert (emp_mean - target_mean).abs().max().item() < 4.5 * se
    assert (emp_var - target_var).abs().max().item() < 0.12 * target_var


# ---------------------------------------------------------------------------
# 3. Proposition verification: Unbiased VJP & closed-form Frobenius variance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("largest", [True, False])
def test_vjp_unbiasedness_and_closed_form_frobenius_variance(largest):
    tau = 0.65
    g = torch.Generator().manual_seed(77)
    N, O, I = 3, 4, 9
    x = torch.randn(N, I, generator=g, dtype=torch.float64, requires_grad=True)
    w = torch.randn(O, I, generator=g, dtype=torch.float64, requires_grad=True)
    q = torch.randn(N, O, generator=g, dtype=torch.float64)

    # Exact soft-tropical analytical gradients & closed-form variance
    scores = x[:, None, :] + w[None, :, :]  # (N, O, I)
    soft_out = (
        F.tropical_softmax(scores, tau=tau, dim=-1)
        if largest
        else F.tropical_softmin(scores, tau=tau, dim=-1)
    )
    exact_gx, exact_gw = torch.autograd.grad(soft_out, (x, w), grad_outputs=q)

    with torch.no_grad():
        probs = torch.softmax((scores if largest else -scores) / tau, dim=-1)  # (N, O, I)
        # Closed-form theorem: E[||g_hat - E[g_hat]||_F^2] = sum_{a,j} q_{a,j}^2 (1 - sum_i p_{a,j,i}^2)
        gini = 1.0 - (probs ** 2).sum(dim=-1)  # (N, O)
        theo_frob_var = ((q ** 2) * gini).sum().item()
        upper_bound = (1.0 - 1.0 / I) * (q ** 2).sum().item()
        assert theo_frob_var <= upper_bound + 1e-12

    fn = F.tropical_dilation if largest else F.tropical_linear
    n_mc = 1500
    gx_samples = torch.empty((n_mc, N, I), dtype=torch.float64)
    gw_samples = torch.empty((n_mc, O, I), dtype=torch.float64)

    for m in range(n_mc):
        xm = x.detach().clone().requires_grad_(True)
        wm = w.detach().clone().requires_grad_(True)
        with gumbel_route(tau=tau, seed=100_000 + m):
            ym = fn(xm, wm)
        ym.backward(q)
        gx_samples[m] = xm.grad
        gw_samples[m] = wm.grad

    mean_gx = gx_samples.mean(dim=0)
    mean_gw = gw_samples.mean(dim=0)

    # Unbiasedness check (within 4.5 Monte-Carlo standard errors per coordinate)
    coord_var_gx = ((q ** 2)[:, :, None] * probs * (1.0 - probs)).sum(dim=1)
    coord_var_gw = ((q ** 2)[:, :, None] * probs * (1.0 - probs)).sum(dim=0)
    se_gx = torch.sqrt(coord_var_gx / n_mc).clamp_min(1e-6)
    se_gw = torch.sqrt(coord_var_gw / n_mc).clamp_min(1e-6)
    assert ((mean_gx - exact_gx).abs() / se_gx).max().item() < 4.5
    assert ((mean_gw - exact_gw).abs() / se_gw).max().item() < 4.5

    # Closed-form total Frobenius variance check for BOTH grad_x and grad_w!
    emp_frob_var_gx = ((gx_samples - exact_gx.unsqueeze(0)) ** 2).sum(dim=(1, 2)).mean().item()
    emp_frob_var_gw = ((gw_samples - exact_gw.unsqueeze(0)) ** 2).sum(dim=(1, 2)).mean().item()
    assert abs(emp_frob_var_gx - theo_frob_var) / theo_frob_var < 0.08
    assert abs(emp_frob_var_gw - theo_frob_var) / theo_frob_var < 0.08


def test_variance_vanishes_as_tau_approaches_zero():
    """Unlike REINFORCE (O(1/tau^2)), Gumbel-Route pathwise variance -> 0 as tau -> 0."""
    x = torch.tensor([[0.0, 2.0, 0.3, -1.0]], dtype=torch.float64)
    w = torch.tensor([[0.1, 1.5, -0.2, 0.0]], dtype=torch.float64)
    q = torch.tensor([[1.0]], dtype=torch.float64)

    gw_low = []
    for m in range(128):
        wm = w.clone().requires_grad_(True)
        with gumbel_route(tau=0.02, seed=5000 + m):
            y = F.tropical_dilation(x, wm)
        y.backward(q)
        gw_low.append(wm.grad)
    var_low = torch.stack(gw_low, dim=0).var(dim=0).sum().item()
    assert var_low == 0.0  # Margin is > 3.0 >> 0.02, so winner index 1 is deterministic!


# ---------------------------------------------------------------------------
# 4. Zero floating-point activation retention across all 4 model families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage_mode", ["compact", "packed"])
def test_zero_float_activations_retained_under_gumbel_route_all_models(storage_mode):
    torch.manual_seed(0)
    cases = [
        (
            tt.models.MorphSSM(
                d_model=32, n_layers=2, kernel_size=5, vocab_size=16,
                task_type="lm", dropout=0.0, tau=0.0, use_soft=False,
            ),
            torch.randint(0, 16, (2, 16)),
        ),
        (
            tt.models.TropicalMLP(
                input_dim=32, d_model=32, num_classes=8, n_layers=3, dropout=0.0,
            ),
            torch.randn(4, 32),
        ),
        (
            tt.models.TropicalCNN(
                in_channels=1, channels=(8, 16), num_classes=6,
            ),
            torch.randn(2, 1, 16, 16),
        ),
        (
            tt.models.TropicalTransformer(
                d_model=32, n_heads=2, n_layers=2, d_ff=64, vocab_size=16,
                task_type="lm", dropout=0.0, tau=0.0,
            ),
            torch.randint(0, 16, (2, 12)),
        ),
    ]
    for model, inp in cases:
        if hasattr(model, "set_tau"):
            model.set_tau(0.0)

        with route_storage(storage_mode), measure_saved_tensors(model) as mem_hard:
            out_h = model(inp)
            out_h.sum().backward()

        model.zero_grad(set_to_none=True)
        with route_storage(storage_mode), gumbel_route(tau=0.5, seed=7), measure_saved_tensors(model) as mem_gumbel:
            out_g = model(inp)
            out_g.sum().backward()

        assert mem_gumbel["float_activation_bytes"] == 0, type(model).__name__
        assert mem_gumbel["route_bytes"] == mem_hard["route_bytes"], type(model).__name__
        assert mem_gumbel["route_bytes"] > 0


def test_gumbel_topk_zero_float_activations_and_exploratory_diversity():
    x = torch.zeros(1, 16, dtype=torch.float32, requires_grad=True)
    w = torch.linspace(0.0, 0.5, 16).unsqueeze(0).repeat(4, 1).requires_grad_(True)

    # At tau=0, only the top-2 indices (15, 14) ever receive gradient.
    w_hard = w.detach().clone().requires_grad_(True)
    with route_storage("packed"), measure_saved_tensors() as mem_h:
        F.tropical_topk(x, w_hard, None, k=2).sum().backward()
    assert mem_h["float_activation_bytes"] == 0
    assert (w_hard.grad != 0).sum().item() == 4 * 2

    # Across 20 Gumbel-Top-2 draws at tau=1.0, active weight coverage visits nearly all 64 weights
    # while STILL saving 0 B float activations and the exact same packed route bytes!
    visited = torch.zeros_like(w, dtype=torch.bool)
    for step in range(20):
        ws = w.detach().clone().requires_grad_(True)
        with route_storage("packed"), gumbel_route(tau=1.0, seed=100 + step), measure_saved_tensors() as mem_g:
            F.tropical_topk(x.detach(), ws, None, k=2).sum().backward()
        assert mem_g["float_activation_bytes"] == 0
        assert mem_g["route_bytes"] == mem_h["route_bytes"]
        visited |= ws.grad != 0
    assert visited.float().mean().item() > 0.85


# ---------------------------------------------------------------------------
# 5. Scheduler, layer-wise seed independence, and exception safety
# ---------------------------------------------------------------------------


def test_per_layer_seed_independence_and_reproducibility():
    x = torch.zeros(8, 32)
    w = torch.zeros(32, 32)  # identical zero scores -> winner depends purely on Gumbel noise

    with gumbel_route(tau=1.0, seed=555):
        y1 = F.tropical_dilation(x, w)
        y2 = F.tropical_dilation(x, w)  # second op in same forward gets distinct SplitMix64 seed!
    assert not torch.equal(y1, y2)

    # Re-entering with the same seed reproduces both layers bit-identically.
    with gumbel_route(tau=1.0, seed=555):
        y1_rep = F.tropical_dilation(x, w)
        y2_rep = F.tropical_dilation(x, w)
    assert torch.equal(y1, y1_rep)
    assert torch.equal(y2, y2_rep)


@pytest.mark.parametrize("schedule", ["cosine", "exponential", "linear"])
def test_scheduler_monotonic_decay_and_context_restore(schedule):
    sched = GumbelRouteScheduler(
        tau_start=1.0, tau_end=0.05, total_steps=10, schedule=schedule, base_seed=42
    )
    taus = [sched.tau]
    for _ in range(10):
        with sched.context(advance=True) as active:
            assert active == pytest.approx(taus[-1])
            assert get_gumbel_tau() == pytest.approx(active)
        assert get_gumbel_tau() == 0.0
        taus.append(sched.tau)
    assert taus[0] == pytest.approx(1.0)
    assert taus[-1] == pytest.approx(0.05)
    assert all(taus[i] >= taus[i + 1] - 1e-12 for i in range(len(taus) - 1))

    # Exception inside gumbel_route restores previous tau cleanly.
    with pytest.raises(RuntimeError, match="boom"):
        with gumbel_route(0.8, seed=1):
            assert get_gumbel_tau() == pytest.approx(0.8)
            raise RuntimeError("boom")
    assert get_gumbel_tau() == 0.0


def test_gumbel_route_ablation_tiny_runner_zero_float_state():
    """End-to-end smoke check on scripts.route_certificates.gumbel_route_ablation."""
    from scripts.route_certificates.gumbel_route_ablation import run_ablation

    report = run_ablation(device_name="cpu", scale="tiny", regime="both", seeds=(0,))
    assert report["schema"] == "tikitorch.gumbel_route_ablation.v2"
    assert set(report["regimes"]) == {"box_dead_init", "deep_dep"}
    for reg_block in report["regimes"].values():
        by_arm = {row["arm"]: row for row in reg_block["summary"]}
        assert set(by_arm) == {
            "hard_k1",
            "gumbel_k1",
            "topk_k2",
            "topk_k4",
            "topk_k8",
            "dense_soft_warmup",
        }
        for route_arm in ("hard_k1", "gumbel_k1", "topk_k2", "topk_k4", "topk_k8"):
            assert by_arm[route_arm]["float_activation_bytes"] == 0
            assert by_arm[route_arm]["route_bytes"] > 0
        assert by_arm["gumbel_k1"]["route_bytes"] == by_arm["hard_k1"]["route_bytes"]
        assert by_arm["gumbel_k1"]["active_weight_coverage_mean"] > by_arm["hard_k1"]["active_weight_coverage_mean"]
        assert by_arm["dense_soft_warmup"]["float_activation_bytes"] > 50 * by_arm["gumbel_k1"]["route_bytes"]
