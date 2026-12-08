"""Multi-seed bits-vs.-trainability ablation for Gumbel-Route tropical training.

Compares six training arms on an identical 4-layer Dilation-Erosion Perceptron
(DEP; Charisopoulos & Maragos, 2017; Fotopoulos & Maragos, 2025, Thm. 3.4) deep
tropical architecture across multiple random seeds, holding initialization,
mini-batch sequence, optimizer, and step budget identical across arms:

  1. ``hard_k1``           : Deterministic hard argmax/argmin (k=1, tau=0, packed routes).
  2. ``gumbel_k1``         : 1-winner stateless Philox Gumbel-Route cosine annealing
                             followed by tau=0 consolidation (k=1, packed routes,
                             0 B float activations & 0 B saved RNG noise, eval at tau=0).
  3. ``topk_k2``           : Route-sufficient multi-winner tropical_topk (k=2, tau=0).
  4. ``topk_k4``           : Route-sufficient multi-winner tropical_topk (k=4, tau=0).
  5. ``topk_k8``           : Route-sufficient multi-winner tropical_topk (k=8, tau=0).
  6. ``dense_soft_warmup`` : Standard dense logsumexp soft-to-hard annealing (retains
                             dense 3-D floating-point candidate tensors during training,
                             hardened to k=1, tau=0 at evaluation).

Tracked metrics per arm:
  * Trunk saved autograd bytes (``float_activation_bytes``, packed ``route_bytes``,
    logical ``bits_per_branch_output``, and explicit ``loss_boundary_bytes``)
  * Peak step memory: ``torch.cuda.max_memory_allocated`` on CUDA; exact retained +
    peak transient 3-D candidate workspace bytes on CPU (without installing a
    ``TorchDispatchMode`` that would bypass ``cpp_backend``)
  * Per-step gradient density & cumulative active-weight coverage
  * Early & late deterministic route churn on a fixed probe batch
  * Median full-step wall-clock latency (ms) and held-out hard (tau=0) test accuracy

Usage:
    python -m scripts.route_certificates.gumbel_route_ablation --device cpu
    python -m scripts.route_certificates.gumbel_route_ablation --device cuda --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as tF

import tikitorch as tt
from tikitorch import functional as F
from tikitorch.autodiff import (
    GumbelRouteScheduler,
    bits_for_cardinality,
    measure_saved_tensors,
    route_storage,
)
from tikitorch.backend import cpp_backend, triton_backend


ARMS = (
    "hard_k1",
    "gumbel_k1",
    "topk_k2",
    "topk_k4",
    "topk_k8",
    "dense_soft_warmup",
)


# ---------------------------------------------------------------------------
# Non-convex multi-modal polyhedral cluster classification benchmark
# ---------------------------------------------------------------------------


def make_multimodal_polyhedral_dataset(
    n_train: int,
    n_test: int,
    input_dim: int = 24,
    num_classes: int = 16,
    modes_per_class: int = 3,
    noise_std: float = 0.48,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a balanced 16-class non-convex multi-cluster dataset in R^d.

    Each class consists of ``modes_per_class`` disjoint cluster centroids in
    ``R^{input_dim}`` (48 distinct modes for 16 classes), corrupted by isotropic
    noise. Separating disjoint multi-modal regions requires genuine non-convex
    max-min (dilation + erosion) composition rather than a single tropical cone.
    """
    g = torch.Generator().manual_seed(seed)
    total = n_train + n_test
    centroids = 2.05 * torch.randn(num_classes, modes_per_class, input_dim, generator=g)
    perm = torch.randperm(total, generator=g)
    y = (torch.arange(total) % num_classes)[perm]
    modes = torch.randint(0, modes_per_class, (total,), generator=g)
    x = centroids[y, modes] + noise_std * torch.randn(total, input_dim, generator=g)
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


# ---------------------------------------------------------------------------
# Regime A: Sub-threshold Dead-Prototype Morphological Hyperbox Classifier
# ---------------------------------------------------------------------------


class MorphBoxNet(nn.Module):
    """2-layer dual-rail Morphological Hyperbox Classifier (Charisopoulos & Maragos, 2017).

    Takes dual-rail input ``[x, -x] in R^{2d}``. Layer 1 (``tropical_linear``, min-plus)
    evaluates ``D`` closed l_inf hyperboxes ``h_j(x) = min_i([x,-x]_i + w_{j,i})``;
    Layer 2 (``tropical_dilation``, max-plus) forms class-wise unions of hyperboxes.
    Initializing most hyperboxes slightly sub-threshold (``[-0.95, -0.45]`` vs. a
    handful of initially active prototypes in ``[-0.15, 0.15]``) models the classic
    dead-dendrite trap where deterministic ``argmax`` and small-k ``topk`` never
    update inactive prototypes.
    """

    def __init__(
        self,
        raw_input_dim: int,
        d_model: int,
        num_classes: int,
        *,
        k: int = 1,
        n_active_init: int = 4,
        init_seed: int = 0,
    ) -> None:
        super().__init__()
        self.raw_input_dim = raw_input_dim
        self.dual_dim = 2 * raw_input_dim
        self.d_model = d_model
        self.num_classes = num_classes
        self.k = k

        g = torch.Generator().manual_seed(init_seed)
        wb = torch.empty(d_model, self.dual_dim).uniform_(-0.95, -0.45, generator=g)
        wb[: min(n_active_init, d_model)].uniform_(-0.15, 0.15, generator=g)
        self.w_box = nn.Parameter(wb)
        self.w_cls = nn.Parameter(
            torch.empty(num_classes, d_model).uniform_(-0.30, 0.30, generator=g)
        )
        self.b_cls = nn.Parameter(torch.zeros(num_classes))

    @property
    def trunk_weights(self) -> list[nn.Parameter]:
        return [self.w_box, self.w_cls]

    def forward(
        self,
        x_raw: torch.Tensor,
        *,
        use_soft: bool = False,
        soft_tau: float = 1.0,
    ) -> torch.Tensor:
        xin = torch.cat([x_raw, -x_raw], dim=-1)
        if use_soft:
            hbox = F.tropical_softmin(xin[:, None, :] + self.w_box[None, :, :], tau=soft_tau, dim=-1)
            return F.tropical_softmax(hbox[:, None, :] + self.w_cls[None, :, :], tau=soft_tau, dim=-1) + self.b_cls
        if self.k > 1:
            inv_k = 1.0 / float(self.k)
            hbox = -F.tropical_topk(-xin, -self.w_box, None, k=self.k) * inv_k
            return F.tropical_topk(hbox, self.w_cls, None, k=self.k) * inv_k + self.b_cls
        hbox = F.tropical_linear(xin, self.w_box)
        return F.tropical_dilation(hbox, self.w_cls) + self.b_cls

    @torch.no_grad()
    def hard_routes_on_probe(self, x_probe_raw: torch.Tensor) -> list[torch.Tensor]:
        xin = torch.cat([x_probe_raw, -x_probe_raw], dim=-1)
        sb = xin[:, None, :] + self.w_box[None, :, :]
        if self.k == 1:
            hbox, rb = F._first_extreme_last_dim(sb, largest=False)
            sc = hbox[:, None, :] + self.w_cls[None, :, :]
            _, rc = F._first_extreme_last_dim(sc, largest=True)
        else:
            inv_k = 1.0 / float(self.k)
            selb, rb = F.stable_topk(sb, self.k, largest=False, dim=-1)
            hbox = selb.sum(dim=-1) * inv_k
            sc = hbox[:, None, :] + self.w_cls[None, :, :]
            _, rc = F.stable_topk(sc, self.k, largest=True, dim=-1)
        return [rb, rc]


# ---------------------------------------------------------------------------
# Regime B: Deep 4-Layer Dilation-Erosion Perceptron (DEP) Stack
# ---------------------------------------------------------------------------


class DeepDEPStack(nn.Module):
    """4-layer non-residual Dilation-Erosion Perceptron (DEP) tropical network.

    Each hidden block computes a dyadic shift-add convex combination of max-plus
    dilation and min-plus erosion followed by route-sufficient ``TropicalLayerNorm``:

        h_{l+1} = TropicalLayerNorm( 0.5 * dilation(h_l, W^+_l) + 0.5 * erosion(h_l, W^-_l) )

    By Fotopoulos & Maragos (2025, Thm. 3.4) and Charisopoulos & Maragos (2017),
    combining max-plus and min-plus branches prevents algebraic collapse to a single
    max-linear map and yields universal approximation, while omitting residual skip
    bypasses isolates gradient routing through the four composed tropical layers.
    Every operator in the hard/Gumbel/top-k trunk retains 0 B float activations.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_classes: int,
        *,
        n_hidden: int = 4,
        k: int = 1,
        init_seed: int = 0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_classes = num_classes
        self.n_hidden = n_hidden
        self.k = k

        g = torch.Generator().manual_seed(init_seed)
        dims = [input_dim] + [d_model] * n_hidden
        self.w_dil = nn.ParameterList()
        self.w_ero = nn.ParameterList()
        self.norms = nn.ModuleList()

        for li in range(n_hidden):
            # Skewed realistic initialization: column offsets make a small subset of
            # coordinates initially dominant, inducing dead-dendrite starvation when
            # training deterministically at k=1, tau=0.
            wd = 0.35 * torch.randn(dims[li + 1], dims[li], generator=g)
            col_d = 1.35 * torch.randn(1, dims[li], generator=g)
            we = 0.35 * torch.randn(dims[li + 1], dims[li], generator=g)
            col_e = -1.35 * torch.randn(1, dims[li], generator=g)
            self.w_dil.append(nn.Parameter(wd + col_d))
            self.w_ero.append(nn.Parameter(we + col_e))
            self.norms.append(tt.nn.TropicalLayerNorm(dims[li + 1]))

        self.head_dil = nn.Parameter(0.35 * torch.randn(num_classes, d_model, generator=g))
        self.head_ero = nn.Parameter(0.35 * torch.randn(num_classes, d_model, generator=g))
        self.head_bias = nn.Parameter(torch.zeros(num_classes))

    @property
    def trunk_weights(self) -> list[nn.Parameter]:
        return [*self.w_dil, *self.w_ero]

    def _dep_combine(
        self,
        h: torch.Tensor,
        wd: torch.Tensor,
        we: torch.Tensor,
        *,
        use_soft: bool,
        soft_tau: float,
    ) -> torch.Tensor:
        if use_soft:
            d = F.tropical_softmax(h[:, None, :] + wd[None, :, :], tau=soft_tau, dim=-1)
            e = F.tropical_softmin(h[:, None, :] + we[None, :, :], tau=soft_tau, dim=-1)
        elif self.k == 1:
            d = F.tropical_dilation(h, wd)
            e = F.tropical_linear(h, we)
        else:
            inv_k = 1.0 / float(self.k)
            d = F.tropical_topk(h, wd, None, k=self.k) * inv_k
            e = -F.tropical_topk(-h, -we, None, k=self.k) * inv_k
        return 0.5 * d + 0.5 * e

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_soft: bool = False,
        soft_tau: float = 1.0,
    ) -> torch.Tensor:
        h = x
        for wd, we, norm in zip(self.w_dil, self.w_ero, self.norms):
            h = norm(self._dep_combine(h, wd, we, use_soft=use_soft, soft_tau=soft_tau))
        return self._dep_combine(
            h, self.head_dil, self.head_ero, use_soft=use_soft, soft_tau=soft_tau
        ) + self.head_bias

    @torch.no_grad()
    def hard_routes_on_probe(self, x_probe: torch.Tensor) -> list[torch.Tensor]:
        """Return deterministic (tau=0) winner indices across all hidden DEP branches."""
        routes: list[torch.Tensor] = []
        h = x_probe
        for wd, we, norm in zip(self.w_dil, self.w_ero, self.norms):
            sd = h[:, None, :] + wd[None, :, :]
            se = h[:, None, :] + we[None, :, :]
            if self.k == 1:
                yd, rd = F._first_extreme_last_dim(sd, largest=True)
                ye, re = F._first_extreme_last_dim(se, largest=False)
            else:
                inv_k = 1.0 / float(self.k)
                seld, rd = F.stable_topk(sd, self.k, largest=True, dim=-1)
                sele, re = F.stable_topk(se, self.k, largest=False, dim=-1)
                yd = seld.sum(dim=-1) * inv_k
                ye = sele.sum(dim=-1) * inv_k
            routes.extend((rd, re))
            h = norm(0.5 * yd + 0.5 * ye)
        return routes


def _build_regime_model(
    regime: str,
    *,
    input_dim: int,
    d_model: int,
    num_classes: int,
    n_hidden: int,
    k: int,
    init_seed: int,
) -> nn.Module:
    if regime == "box_dead_init":
        return MorphBoxNet(
            raw_input_dim=input_dim,
            d_model=d_model,
            num_classes=num_classes,
            k=k,
            n_active_init=4,
            init_seed=init_seed,
        )
    if regime == "deep_dep":
        return DeepDEPStack(
            input_dim=input_dim,
            d_model=d_model,
            num_classes=num_classes,
            n_hidden=n_hidden,
            k=k,
            init_seed=init_seed,
        )
    raise ValueError(f"unknown regime {regime!r}")


def _peak_transient_candidate_bytes(
    arm: str,
    *,
    regime: str,
    batch_size: int,
    input_dim: int,
    d_model: int,
    elem_bytes: int = 4,
    using_cpp: bool,
) -> int:
    """Analytical largest live 3-D candidate workspace during a single forward op."""
    if arm in ("hard_k1", "gumbel_k1") and using_cpp:
        return 0
    max_in = max(2 * input_dim, d_model) if regime == "box_dead_init" else max(input_dim, d_model)
    max_out = d_model
    return int(batch_size * max_out * max_in * elem_bytes)


# ---------------------------------------------------------------------------
# Single-arm runner
# ---------------------------------------------------------------------------


def _run_single_arm_seed(
    arm: str,
    seed: int,
    dataset: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    regime: str,
    device: torch.device,
    d_model: int,
    n_hidden: int,
    steps: int,
    warmup_steps: int,
    batch_size: int,
    lr: float,
    tau_start: float,
    tau_end: float,
    hold_lr_in_warmup: bool = False,
) -> dict[str, Any]:
    x_train, y_train, x_test, y_test = [t.to(device) for t in dataset]
    input_dim = int(x_train.shape[1])
    num_classes = int(y_train.max().item()) + 1

    k_map = {
        "hard_k1": 1,
        "gumbel_k1": 1,
        "topk_k2": 2,
        "topk_k4": 4,
        "topk_k8": 8,
        "dense_soft_warmup": 1,
    }
    k = k_map[arm]
    model = _build_regime_model(
        regime,
        input_dim=input_dim,
        d_model=d_model,
        num_classes=num_classes,
        n_hidden=n_hidden,
        k=k,
        init_seed=1000 + seed,
    ).to(device)

    wd_reg = 0.0 if regime == "box_dead_init" else 1e-4
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=wd_reg
    )
    lr_sched = (
        None
        if hold_lr_in_warmup
        else torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps, eta_min=lr * 0.03
        )
    )
    gumbel_sched = GumbelRouteScheduler(
        tau_start=tau_start,
        tau_end=tau_end,
        total_steps=warmup_steps,
        schedule="cosine",
        base_seed=50_000 + seed * 997,
        hard_value=False,
    )

    x_probe = x_test[: min(128, x_test.shape[0])]
    prev_routes = model.hard_routes_on_probe(x_probe)
    probe_interval = max(10, steps // 8)
    churn_history: list[tuple[int, float]] = []

    # 1. Measure exact trunk saved autograd bytes (excluding the external cross_entropy
    #    loss boundary, reported separately for transparent accounting).
    probe_model = _build_regime_model(
        regime,
        input_dim=input_dim,
        d_model=d_model,
        num_classes=num_classes,
        n_hidden=n_hidden,
        k=k,
        init_seed=1000 + seed,
    ).to(device)
    xb0 = x_train[:batch_size]
    yb0 = y_train[:batch_size]

    use_soft_0 = arm == "dense_soft_warmup"
    with route_storage("packed"), measure_saved_tensors(probe_model) as trunk_stats:
        if arm == "gumbel_k1":
            with tt.autodiff.gumbel_route(tau=tau_start, seed=777):
                logits0 = probe_model(xb0)
        else:
            logits0 = probe_model(xb0, use_soft=use_soft_0, soft_tau=tau_start)
    loss0 = tF.cross_entropy(logits0, yb0)
    loss0.backward()
    loss_boundary_bytes = int(logits0.numel() * logits0.element_size())
    probe_model.zero_grad(set_to_none=True)

    # Measure CUDA peak memory if on GPU (no TorchDispatchMode on CPU so cpp_backend runs natively).
    cuda_peak_bytes = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        with route_storage("packed"):
            if arm == "gumbel_k1":
                with tt.autodiff.gumbel_route(tau=tau_start, seed=778):
                    out_m = probe_model(xb0)
            else:
                out_m = probe_model(xb0, use_soft=use_soft_0, soft_tau=tau_start)
            tF.cross_entropy(out_m, yb0).backward()
        torch.cuda.synchronize(device)
        cuda_peak_bytes = int(torch.cuda.max_memory_allocated(device))
    del probe_model

    using_native_tiled = (
        (device.type == "cpu" and cpp_backend.cpp_available())
        or (device.type == "cuda" and triton_backend.triton_available())
    )
    transient_cand_bytes = _peak_transient_candidate_bytes(
        arm,
        regime=regime,
        batch_size=batch_size,
        input_dim=input_dim,
        d_model=d_model,
        elem_bytes=x_train.element_size(),
        using_cpp=using_native_tiled,
    )

    # 2. Main training loop (identical mini-batch sequence per seed)
    batch_gen = torch.Generator().manual_seed(9000 + seed)
    trunk_params = model.trunk_weights
    ever_active = [torch.zeros_like(w, dtype=torch.bool) for w in trunk_params]
    step_densities: list[float] = []
    step_times_ms: list[float] = []

    for step in range(1, steps + 1):
        idx = torch.randint(0, x_train.shape[0], (batch_size,), generator=batch_gen).to(device)
        xb = x_train[idx]
        yb = y_train[idx]

        in_warmup = step <= warmup_steps
        if hold_lr_in_warmup:
            if in_warmup:
                cur_lr = lr
            else:
                p_lr = (step - warmup_steps) / float(max(1, steps - warmup_steps))
                cur_lr = (lr * 0.02) + (lr - lr * 0.02) * 0.5 * (1.0 + math.cos(math.pi * p_lr))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
        if in_warmup:
            progress = (step - 1) / float(max(1, warmup_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            cur_soft_tau = tau_end + (tau_start - tau_end) * cosine
        else:
            cur_soft_tau = 0.0

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with route_storage("packed"):
            if arm == "gumbel_k1" and in_warmup:
                with gumbel_sched.context(advance=True):
                    logits = model(xb)
            elif arm == "dense_soft_warmup" and in_warmup:
                logits = model(xb, use_soft=True, soft_tau=cur_soft_tau)
            else:
                logits = model(xb, use_soft=False)
            loss = tF.cross_entropy(logits, yb)
        loss.backward()

        with torch.no_grad():
            nonzero_step = 0
            total_w = 0
            for li, w in enumerate(trunk_params):
                if w.grad is not None:
                    nz = w.grad != 0
                    ever_active[li] |= nz
                    nonzero_step += int(nz.sum().item())
                total_w += w.numel()
            step_densities.append(nonzero_step / float(max(1, total_w)))

        optimizer.step()
        if lr_sched is not None:
            lr_sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if step % probe_interval == 0 or step == steps:
            cur_routes = model.hard_routes_on_probe(x_probe)
            changed = sum(
                int((cr != pr).sum().item()) for cr, pr in zip(cur_routes, prev_routes)
            )
            total_r = sum(cr.numel() for cr in cur_routes)
            churn_history.append((step, changed / float(max(1, total_r))))
            prev_routes = cur_routes

    # 3. Evaluate STRICTLY in deterministic hard mode (tau = 0, use_soft = False)
    model.eval()
    with torch.no_grad(), route_storage("compact"):
        train_preds = model(x_train, use_soft=False).argmax(dim=-1)
        test_preds = model(x_test, use_soft=False).argmax(dim=-1)
        train_acc = float((train_preds == y_train).float().mean().item())
        test_acc = float((test_preds == y_test).float().mean().item())

    active_coverage = (
        sum(int(m.sum().item()) for m in ever_active)
        / float(sum(m.numel() for m in ever_active))
    )
    max_card = d_model if regime == "deep_dep" else max(2 * input_dim, d_model)
    bits_per_branch_output = (
        0 if arm == "dense_soft_warmup" else k * bits_for_cardinality(max_card)
    )
    trunk_saved = int(trunk_stats["float_activation_bytes"] + trunk_stats["route_bytes"])

    return {
        "regime": regime,
        "arm": arm,
        "seed": seed,
        "k": k,
        "bits_per_branch_output": bits_per_branch_output,
        "float_activation_bytes": int(trunk_stats["float_activation_bytes"]),
        "route_bytes": int(trunk_stats["route_bytes"]),
        "loss_boundary_float_bytes": loss_boundary_bytes,
        "trunk_saved_bytes": trunk_saved,
        "peak_transient_candidate_bytes": transient_cand_bytes,
        "saved_plus_workspace_bytes": trunk_saved + transient_cand_bytes,
        "cuda_peak_allocated_bytes": cuda_peak_bytes,
        "step_grad_density": float(statistics.mean(step_densities)),
        "active_weight_coverage": float(active_coverage),
        "route_churn_early": float(churn_history[0][1]) if churn_history else 0.0,
        "route_churn_late": float(churn_history[-1][1]) if churn_history else 0.0,
        "median_step_ms": float(
            statistics.median(step_times_ms[2:]) if len(step_times_ms) > 2 else step_times_ms[-1]
        ),
        "train_acc_hard": train_acc,
        "test_acc_hard": test_acc,
    }


def _regime_config(regime: str, scale: str) -> dict[str, Any]:
    if regime == "box_dead_init":
        if scale == "tiny":
            return dict(
                n_train=192, n_test=96, input_dim=8, num_classes=8,
                modes_per_class=2, noise_std=0.35,
                d_model=32, n_hidden=1, steps=36, warmup_steps=18,
                batch_size=32, lr=0.14, tau_start=0.55, tau_end=0.03,
                hold_lr_in_warmup=True,
            )
        return dict(
            n_train=1536, n_test=512, input_dim=16, num_classes=16,
            modes_per_class=3, noise_std=0.35,
            d_model=128, n_hidden=1, steps=460, warmup_steps=200,
            batch_size=64, lr=0.15, tau_start=0.55, tau_end=0.03,
            hold_lr_in_warmup=True,
        )
    if scale == "tiny":
        return dict(
            n_train=192, n_test=96, input_dim=16, num_classes=8,
            modes_per_class=2, noise_std=0.45,
            d_model=32, n_hidden=3, steps=32, warmup_steps=20,
            batch_size=32, lr=0.06, tau_start=0.35, tau_end=0.02,
            hold_lr_in_warmup=False,
        )
    return dict(
        n_train=1536, n_test=512, input_dim=24, num_classes=16,
        modes_per_class=3, noise_std=0.48,
        d_model=128, n_hidden=4, steps=360, warmup_steps=220,
        batch_size=64, lr=0.06, tau_start=0.38, tau_end=0.02,
        hold_lr_in_warmup=False,
    )


def _run_single_regime(
    regime: str,
    *,
    device: torch.device,
    scale: str,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    cfg = _regime_config(regime, scale)
    dataset = make_multimodal_polyhedral_dataset(
        cfg["n_train"],
        cfg["n_test"],
        input_dim=cfg["input_dim"],
        num_classes=cfg["num_classes"],
        modes_per_class=cfg["modes_per_class"],
        noise_std=cfg["noise_std"],
    )

    per_run: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for arm in ARMS:
        arm_runs = [
            _run_single_arm_seed(
                arm,
                s,
                dataset,
                regime=regime,
                device=device,
                d_model=cfg["d_model"],
                n_hidden=cfg["n_hidden"],
                steps=cfg["steps"],
                warmup_steps=cfg["warmup_steps"],
                batch_size=cfg["batch_size"],
                lr=cfg["lr"],
                tau_start=cfg["tau_start"],
                tau_end=cfg["tau_end"],
                hold_lr_in_warmup=cfg["hold_lr_in_warmup"],
            )
            for s in seeds
        ]
        per_run.extend(arm_runs)

        test_accs = [r["test_acc_hard"] for r in arm_runs]
        train_accs = [r["train_acc_hard"] for r in arm_runs]
        coverages = [r["active_weight_coverage"] for r in arm_runs]
        densities = [r["step_grad_density"] for r in arm_runs]
        churn_e = [r["route_churn_early"] for r in arm_runs]
        churn_l = [r["route_churn_late"] for r in arm_runs]
        step_ms = [r["median_step_ms"] for r in arm_runs]

        r0 = arm_runs[0]
        summaries.append({
            "regime": regime,
            "arm": arm,
            "k": r0["k"],
            "n_seeds": len(seeds),
            "bits_per_branch_output": r0["bits_per_branch_output"],
            "float_activation_bytes": r0["float_activation_bytes"],
            "route_bytes": r0["route_bytes"],
            "loss_boundary_float_bytes": r0["loss_boundary_float_bytes"],
            "trunk_saved_bytes": r0["trunk_saved_bytes"],
            "peak_transient_candidate_bytes": r0["peak_transient_candidate_bytes"],
            "saved_plus_workspace_bytes": r0["saved_plus_workspace_bytes"],
            "cuda_peak_allocated_bytes": r0["cuda_peak_allocated_bytes"],
            "step_grad_density_mean": statistics.mean(densities),
            "active_weight_coverage_mean": statistics.mean(coverages),
            "active_weight_coverage_std": statistics.stdev(coverages) if len(coverages) > 1 else 0.0,
            "route_churn_early_mean": statistics.mean(churn_e),
            "route_churn_late_mean": statistics.mean(churn_l),
            "median_step_ms": statistics.median(step_ms),
            "train_acc_hard_mean": statistics.mean(train_accs),
            "test_acc_hard_mean": statistics.mean(test_accs),
            "test_acc_hard_std": statistics.stdev(test_accs) if len(test_accs) > 1 else 0.0,
        })

    arch_desc = (
        "MorphBoxNet(2-layer dual-rail sub-threshold Morphological Hyperbox Classifier)"
        if regime == "box_dead_init"
        else "DeepDEPStack(4-layer non-residual Dilation-Erosion Perceptron + TropicalLayerNorm)"
    )
    return {
        "regime": regime,
        "architecture": arch_desc,
        "config": cfg,
        "summary": summaries,
        "runs": per_run,
    }


def run_ablation(
    *,
    device_name: str = "cpu",
    scale: str = "standard",
    regime: str = "both",
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    device = torch.device(device_name)
    regimes = ("box_dead_init", "deep_dep") if regime == "both" else (regime,)
    regime_blocks = {
        reg: _run_single_regime(reg, device=device, scale=scale, seeds=seeds)
        for reg in regimes
    }
    primary = regime_blocks[regimes[0]]

    return {
        "schema": "tikitorch.gumbel_route_ablation.v2",
        "device": str(device),
        "scale": scale,
        "requested_regime": regime,
        "seeds": list(seeds),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpp_available": cpp_backend.cpp_available(),
        "triton_available": triton_backend.triton_available(),
        "regimes": regime_blocks,
        "summary": primary["summary"],
    }


def _print_table(report: dict[str, Any]) -> None:
    mem_col = "CUDA Peak B" if report["device"].startswith("cuda") else "Saved+Work B"
    for reg_name, block in report["regimes"].items():
        print(
            f"\n[{reg_name}] {block['architecture']}\n"
            f"  device={report['device']}, scale={report['scale']}, seeds={report['seeds']}"
        )
        header = (
            f"{'Arm':<18} {'Bits/Br':>8} {'Float Act B':>12} {'Route B':>9} "
            f"{mem_col:>13} {'Density':>8} {'Coverage':>10} "
            f"{'Churn E->L':>14} {'Step ms':>8} {'Hard Test Acc':>16}"
        )
        print("-" * len(header))
        print(header)
        print("-" * len(header))
        for s in block["summary"]:
            peak = (
                s["cuda_peak_allocated_bytes"]
                if s["cuda_peak_allocated_bytes"] is not None
                else s["saved_plus_workspace_bytes"]
            )
            bits_str = "FP32 3D" if s["arm"] == "dense_soft_warmup" else f"{s['bits_per_branch_output']}b"
            churn_str = f"{100*s['route_churn_early_mean']:4.1f}%->{100*s['route_churn_late_mean']:4.1f}%"
            acc_str = f"{100*s['test_acc_hard_mean']:5.2f} ± {100*s['test_acc_hard_std']:4.2f}%"
            print(
                f"{s['arm']:<18} {bits_str:>8} {s['float_activation_bytes']:>12,} {s['route_bytes']:>9,} "
                f"{peak:>13,} {100*s['step_grad_density_mean']:>7.2f}% "
                f"{100*s['active_weight_coverage_mean']:>9.2f}% {churn_str:>14} "
                f"{s['median_step_ms']:>8.2f} {acc_str:>16}"
            )
        print("-" * len(header))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--scale", default="standard", choices=["tiny", "standard"])
    parser.add_argument(
        "--regime",
        default="both",
        choices=["box_dead_init", "deep_dep", "both"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_ablation(
        device_name=args.device,
        scale=args.scale,
        regime=args.regime,
        seeds=tuple(args.seeds),
    )
    _print_table(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
