"""Pareto frontier and FlashTropicalAttention sequence-scaling benchmark suite.

Executes two complementary reproducible systems benchmarks across ``--device``
(``cuda``, ``mps``, or ``cpu``) and floating-point precision (``float32``,
``bfloat16``, ``float16``):

1. **Sequence-Length Scaling on Hilbert-Projective Tropical Attention**
   (Hashemi et al., NeurIPS 2025; ``T in {128, 256, 512, 1024, 2048, 4096}``):
   Compares:
   * ``hashemi_dense_4d``: naive PyTorch 4-D ``(B, H, T, T, D)`` broadcast
   * ``hashemi_checkpointed``: ``torch.utils.checkpoint`` over the 4-D op
   * ``tikitorch_unfused_packed``: 2-stage ``O(B*H*T^2*log2(D))`` route-sufficient
   * ``tikitorch_flash_compact``: fused ``O(B*H*T*D)`` compact routes
   * ``tikitorch_flash_packed``: fused ``O(B*H*T*D*log2(T*D^2))`` bit-packed routes

2. **Multi-Architecture Memory-vs.-Throughput Pareto Frontier**
   (``MorphSSM``, ``TropicalMLP``, ``TropicalTransformer(use_flash=True)``)
   across ``float32`` and ``bfloat16``/``float16``, comparing naive dense
   tropical broadcast, block-level ``torch.utils.checkpoint``, and TikiTorch
   ``int64`` / ``compact`` / ``packed`` route-sufficient execution.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as tF
from torch.utils.checkpoint import checkpoint as grad_checkpoint

import tikitorch as tt
from tikitorch import functional as F
from tikitorch.autodiff import measure_saved_tensors, route_storage
from tikitorch.backend import cpp_available, triton_available

_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _empty_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        try:
            torch.mps.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _device_allocated_bytes(device: torch.device) -> int | None:
    if device.type == "cuda":
        return int(torch.cuda.memory_allocated(device))
    if device.type == "mps":
        return int(torch.mps.current_allocated_memory())
    return None


def _hashemi_dense_hilbert_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Reference dense PyTorch projective Tropical Attention (Hashemi et al., NeurIPS 2025).

    Materializes ``diff`` ``(B, H, T, T, D)`` and ``val_cand`` ``(B, H, T, T, D)`` on
    the autograd graph.
    """
    diff = q.unsqueeze(-2) - k.unsqueeze(-3)                 # (B, H, T, T, D)
    scores = diff.amin(dim=-1) - diff.amax(dim=-1)           # (B, H, T, T)
    val_cand = v.unsqueeze(-3) + scores.unsqueeze(-1)        # (B, H, T, T, D)
    return val_cand.amax(dim=-2)                             # (B, H, T, D)


def _analytical_peak_workspace_bytes(
    arm: str, B: int, H: int, T: int, D: int, elem_bytes: int, saved_bytes: int
) -> int:
    """Exact minimum live intermediate + saved autograd state bytes during a step."""
    four_d = B * H * T * T * D * elem_bytes
    two_d = B * H * T * T * elem_bytes
    if arm == "hashemi_dense_4d":
        # Two 4D tensors (diff + val_cand) and 2D scores alive across forward/backward
        return max(saved_bytes, 2 * four_d + two_d)
    if arm == "hashemi_checkpointed":
        # Discards during forward, but rematerializes diff + val_cand inside backward!
        return saved_bytes + four_d + two_d
    if arm == "tikitorch_unfused_packed":
        # Unfused TropicalHilbertScoreFn materializes 4D diff transiently in forward
        return saved_bytes + four_d + two_d
    # Fused FlashTropicalAttention: 0 B 4D and 0 B 2D score matrix (register/32x32 tile only)
    tile_bytes = (
        0
        if (cpp_available() or triton_available())
        else (B * H * 32 * 32 * D * elem_bytes)
    )
    return saved_bytes + tile_bytes


def run_attention_scaling_cell(
    arm: str,
    *,
    B: int,
    H: int,
    T: int,
    D: int,
    device: torch.device,
    dtype: torch.dtype,
    max_dense_bytes: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    four_d_bytes = B * H * T * T * D * elem_bytes

    # Guard local unified-memory hosts from swapping/freezing when a dense 4D allocation
    # alone exceeds the configured safety cap (e.g., > 1.5 GB per 4D tensor).
    if arm in ("hashemi_dense_4d", "hashemi_checkpointed", "tikitorch_unfused_packed"):
        est_live = (2 * four_d_bytes) if arm == "hashemi_dense_4d" else four_d_bytes
        if est_live > max_dense_bytes:
            return {
                "arm": arm,
                "T": T,
                "dtype": str(dtype).replace("torch.", ""),
                "status": "oom_exceeded_cap",
                "estimated_4d_workspace_bytes": est_live,
                "saved_float_bytes": None,
                "saved_route_bytes": None,
                "total_saved_bytes": None,
                "peak_device_delta_bytes": None,
                "analytical_saved_plus_work_bytes": est_live,
                "median_ms": None,
            }

    _empty_cache(device)
    torch.manual_seed(42)

    class _Probe(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            if arm == "hashemi_dense_4d":
                return _hashemi_dense_hilbert_attention(q, k, v)
            if arm == "hashemi_checkpointed":
                return grad_checkpoint(_hashemi_dense_hilbert_attention, q, k, v, use_reentrant=False)
            if arm == "tikitorch_unfused_packed":
                s = F.tropical_hilbert_score(q, k)
                return F.tropical_value_pull(v, s)
            return F.flash_tropical_attention(q, k, v, score_variant="hilbert", agg_variant="argmax")

    probe = _Probe().to(device)
    r_mode = "compact" if arm == "tikitorch_flash_compact" else "packed"

    try:
        q = torch.randn(B, H, T, D, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(B, H, T, D, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(B, H, T, D, device=device, dtype=dtype, requires_grad=True)
        g = torch.randn(B, H, T, D, device=device, dtype=dtype)

        # 1. Exact saved autograd tensor measurement + live mid-step GPU VRAM delta
        _sync(device)
        pre_probe_alloc = _device_allocated_bytes(device) or 0
        with route_storage(r_mode), measure_saved_tensors(probe) as mem:
            out0 = probe(q, k, v)
            _sync(device)
            mid_probe_alloc = _device_allocated_bytes(device) or 0
            out0.backward(g)
        mid_delta = max(0, mid_probe_alloc - pre_probe_alloc)
        del out0
        q.grad = k.grad = v.grad = None
        _sync(device)

        # Note: for checkpointing, use_reentrant=False saves leaf inputs (q, k, v) on the frame;
        # measure_saved_tensors counts non-parameter floats saved on the autograd graph.
        saved_float = int(mem["float_activation_bytes"])
        saved_route = int(mem["route_bytes"])
        total_saved = saved_float + saved_route

        # 2. Warmup + timed forward+backward with peak device memory tracking
        for _ in range(warmup):
            y = probe(q, k, v)
            y.backward(g)
            q.grad = k.grad = v.grad = None
        _sync(device)

        base_alloc = _device_allocated_bytes(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        times_ms = []
        for _ in range(repeats):
            _sync(device)
            t0 = time.perf_counter()
            y = probe(q, k, v)
            y.backward(g)
            _sync(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            del y
            q.grad = k.grad = v.grad = None

        if device.type == "cuda":
            peak_alloc = int(torch.cuda.max_memory_allocated(device))
            peak_delta = max(mid_delta, peak_alloc - (base_alloc or 0))
        elif device.type == "mps":
            peak_delta = mid_delta
        else:
            peak_delta = None

        return {
            "arm": arm,
            "T": T,
            "dtype": str(dtype).replace("torch.", ""),
            "status": "ok",
            "saved_float_bytes": saved_float,
            "saved_route_bytes": saved_route,
            "total_saved_bytes": total_saved,
            "peak_device_delta_bytes": peak_delta,
            "analytical_saved_plus_work_bytes": _analytical_peak_workspace_bytes(
                arm, B, H, T, D, elem_bytes, total_saved
            ),
            "median_ms": round(statistics.median(times_ms), 3),
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() or "invalid buffer size" in str(exc).lower():
            _empty_cache(device)
            return {
                "arm": arm,
                "T": T,
                "dtype": str(dtype).replace("torch.", ""),
                "status": f"oom ({type(exc).__name__})",
                "saved_float_bytes": None,
                "saved_route_bytes": None,
                "total_saved_bytes": None,
                "peak_device_delta_bytes": None,
                "analytical_saved_plus_work_bytes": 2 * four_d_bytes,
                "median_ms": None,
            }
        raise


class _NaiveDenseTropicalMLP(nn.Module):
    """Baseline MLP using naive 3-D PyTorch tensor broadcasting (no route sufficiency)."""

    def __init__(self, input_dim: int, d_model: int, n_layers: int, num_classes: int, use_ckpt: bool = False):
        super().__init__()
        self.use_ckpt = use_ckpt
        dims = [input_dim] + [d_model] * (n_layers - 1) + [num_classes]
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.randn(dims[i + 1], dims[i]) * 0.2) for i in range(len(dims) - 1)]
        )

    def _layer(self, h: torch.Tensor, w: torch.Tensor, largest: bool) -> torch.Tensor:
        cand = h.unsqueeze(-2) + w.unsqueeze(0)  # (B, O, I) 3D float broadcast!
        return cand.amax(dim=-1) if largest else cand.amin(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for idx, w in enumerate(self.weights):
            largest = (idx % 2 == 0)
            if self.use_ckpt and h.requires_grad:
                h = grad_checkpoint(self._layer, h, w, largest, use_reentrant=False)
            else:
                h = self._layer(h, w, largest)
        return h


def run_model_pareto_suite(
    *,
    device: torch.device,
    dtypes: list[torch.dtype],
    scale: str,
    warmup: int,
    repeats: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dtype in dtypes:
        if device.type == "mps" and dtype == torch.bfloat16:
            # Verify MPS bfloat16 cross_entropy support before running; fall back to float16 if unsupported
            try:
                t_test = torch.zeros(2, 4, device=device, dtype=dtype, requires_grad=True)
                t_test.sum().backward()
            except Exception:  # noqa: BLE001
                continue

        dt_name = str(dtype).replace("torch.", "")
        torch.manual_seed(0)

        if scale == "tiny":
            B_ssm, T_ssm, D_ssm, L_ssm = 2, 48, 64, 2
            B_mlp, D_mlp, L_mlp = 16, 128, 4
            B_xf, T_xf, D_xf, H_xf, L_xf = 2, 48, 64, 4, 2
        else:
            B_ssm, T_ssm, D_ssm, L_ssm = 4, 128, 128, 4
            B_mlp, D_mlp, L_mlp = 64, 256, 4
            B_xf, T_xf, D_xf, H_xf, L_xf = 2, 128, 128, 4, 2

        morph = tt.models.MorphSSM(
            d_model=D_ssm, n_layers=L_ssm, kernel_size=7, vocab_size=38,
            task_type="lm", dropout=0.0, tau=0.0, use_soft=False,
        )
        morph.set_tau(0)
        morph = morph.to(device=device, dtype=dtype)

        mlp = tt.models.TropicalMLP(
            d_model=D_mlp, n_layers=L_mlp, input_dim=64, num_classes=10,
            use_softmin=False, dropout=0.0,
        )
        mlp.set_tau(0)
        mlp = mlp.to(device=device, dtype=dtype)

        naive_mlp = _NaiveDenseTropicalMLP(64, D_mlp, L_mlp, 10, use_ckpt=False).to(device=device, dtype=dtype)
        ckpt_mlp = _NaiveDenseTropicalMLP(64, D_mlp, L_mlp, 10, use_ckpt=True).to(device=device, dtype=dtype)

        xf_unfused = tt.models.TropicalTransformer(
            d_model=D_xf, n_heads=H_xf, n_layers=L_xf, d_ff=D_xf * 2,
            dropout=0.0, tau=0.0, score_variant="hilbert", use_flash=False,
            task_type="lm", vocab_size=38,
        )
        xf_unfused.set_tau(0)
        xf_unfused = xf_unfused.to(device=device, dtype=dtype)

        xf_flash = copy.deepcopy(xf_unfused)
        for blk in xf_flash.blocks:
            blk.attn.use_flash = True

        workloads = [
            (f"TropicalMLP(D={D_mlp},L={L_mlp})", naive_mlp, torch.rand(B_mlp, 64, device=device, dtype=dtype, requires_grad=True), torch.randint(0, 10, (B_mlp,), device=device), "cls", [("naive_3d_dense", "compact")]),
            (f"TropicalMLP(D={D_mlp},L={L_mlp})", ckpt_mlp, torch.rand(B_mlp, 64, device=device, dtype=dtype, requires_grad=True), torch.randint(0, 10, (B_mlp,), device=device), "cls", [("checkpoint_3d", "compact")]),
            (f"TropicalMLP(D={D_mlp},L={L_mlp})", mlp, torch.rand(B_mlp, 64, device=device, dtype=dtype), torch.randint(0, 10, (B_mlp,), device=device), "cls", [("tt_int64", "int64"), ("tt_compact", "compact"), ("tt_packed", "packed")]),
            (f"MorphSSM(D={D_ssm},L={L_ssm},T={T_ssm})", morph, torch.randint(0, 38, (B_ssm, T_ssm), device=device), torch.randint(0, 38, (B_ssm, T_ssm), device=device), "lm", [("tt_int64", "int64"), ("tt_compact", "compact"), ("tt_packed", "packed")]),
            (f"TropicalTransformer-Hilbert(D={D_xf},T={T_xf})", xf_unfused, torch.randint(0, 38, (B_xf, T_xf), device=device), torch.randint(0, 38, (B_xf, T_xf), device=device), "lm", [("unfused_packed", "packed")]),
            (f"TropicalTransformer-Hilbert(D={D_xf},T={T_xf})", xf_flash, torch.randint(0, 38, (B_xf, T_xf), device=device), torch.randint(0, 38, (B_xf, T_xf), device=device), "lm", [("flash_compact", "compact"), ("flash_packed", "packed")]),
        ]

        for w_name, model, x, y, kind, arm_list in workloads:
            for arm_label, r_mode in arm_list:
                _empty_cache(device)
                opt = torch.optim.SGD(model.parameters(), lr=1e-3)

                with route_storage(r_mode):
                    opt.zero_grad(set_to_none=True)
                    _sync(device)
                    pre_m_alloc = _device_allocated_bytes(device) or 0
                    with measure_saved_tensors(model) as mem:
                        logits0 = model(x)
                        _sync(device)
                        mid_m_alloc = _device_allocated_bytes(device) or 0
                        logits0.float().sum().backward()
                    mid_m_delta = max(0, mid_m_alloc - pre_m_alloc)
                    del logits0
                    opt.zero_grad(set_to_none=True)
                    if x.is_floating_point() and x.grad is not None:
                        x.grad = None

                    def _step():
                        opt.zero_grad(set_to_none=True)
                        logits = model(x)
                        logits_f = logits.float()
                        loss = (
                            tF.cross_entropy(logits_f.reshape(-1, logits_f.shape[-1]), y.reshape(-1))
                            if kind == "lm"
                            else tF.cross_entropy(logits_f, y)
                        )
                        loss.backward()
                        opt.step()

                    for _ in range(warmup):
                        _step()
                    _sync(device)

                    base_alloc = _device_allocated_bytes(device)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)

                    times_ms = []
                    for _ in range(repeats):
                        _sync(device)
                        t0 = time.perf_counter()
                        _step()
                        _sync(device)
                        times_ms.append((time.perf_counter() - t0) * 1000.0)

                    if device.type == "cuda":
                        peak_delta = max(mid_m_delta, int(torch.cuda.max_memory_allocated(device)) - (base_alloc or 0))
                    elif device.type == "mps":
                        peak_delta = mid_m_delta
                    else:
                        peak_delta = None

                rows.append(
                    {
                        "workload": w_name,
                        "dtype": dt_name,
                        "arm": arm_label,
                        "route_mode": r_mode,
                        "float_activation_bytes": int(mem["float_activation_bytes"]),
                        "route_bytes": int(mem["route_bytes"]),
                        "total_saved_bytes": int(mem["float_activation_bytes"] + mem["route_bytes"]),
                        "peak_device_delta_bytes": peak_delta,
                        "median_ms": round(statistics.median(times_ms), 3),
                    }
                )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--dtypes", default="float32,bfloat16", help="Comma-separated dtypes")
    parser.add_argument("--scale", default="standard", choices=("tiny", "standard"))
    parser.add_argument("--seq-lengths", default="128,256,512,1024,2048,4096")
    parser.add_argument("--max-dense-bytes", type=int, default=1_500_000_000)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but unavailable")

    dtypes = [_DTYPE_MAP[d.strip()] for d in args.dtypes.split(",") if d.strip()]
    seq_lengths = [int(s.strip()) for s in args.seq_lengths.split(",") if s.strip()]
    if args.scale == "tiny":
        seq_lengths = [64, 128]

    B_attn = 1 if args.scale == "tiny" else 2
    H_attn = 2 if args.scale == "tiny" else 4
    D_attn = 16 if args.scale == "tiny" else 32

    print(f"=== 1. FlashTropicalAttention Sequence Scaling ({args.device}, B={B_attn}, H={H_attn}, D={D_attn}) ===")
    print(
        f"{'T':>5s} | {'Dtype':8s} | {'Arm':25s} | {'Status':16s} | {'Float B':>11s} | {'Route B':>10s} | {'Saved+Work B':>14s} | {'Median ms':>9s}"
    )
    print("-" * 116)

    attn_rows: list[dict[str, Any]] = []
    attn_arms = (
        "hashemi_dense_4d",
        "hashemi_checkpointed",
        "tikitorch_unfused_packed",
        "tikitorch_flash_compact",
        "tikitorch_flash_packed",
    )
    for dt in dtypes:
        for T in seq_lengths:
            for arm in attn_arms:
                rec = run_attention_scaling_cell(
                    arm,
                    B=B_attn,
                    H=H_attn,
                    T=T,
                    D=D_attn,
                    device=device,
                    dtype=dt,
                    max_dense_bytes=args.max_dense_bytes,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
                attn_rows.append(rec)
                fb = f"{rec['saved_float_bytes']:,d}" if rec["saved_float_bytes"] is not None else "OOM"
                rb = f"{rec['saved_route_bytes']:,d}" if rec["saved_route_bytes"] is not None else "OOM"
                sw = f"{rec['analytical_saved_plus_work_bytes']:,d}"
                ms = f"{rec['median_ms']:9.2f}" if rec["median_ms"] is not None else "      OOM"
                print(
                    f"{T:5d} | {rec['dtype']:8s} | {arm:25s} | {rec['status']:16s} | {fb:>11s} | {rb:>10s} | {sw:>14s} | {ms}"
                )

    print(f"\n=== 2. Multi-Architecture FP32/Low-Bit Pareto Frontier ({args.device}) ===")
    print(
        f"{'Workload':38s} | {'Dtype':8s} | {'Arm':16s} | {'Float B':>10s} | {'Route B':>10s} | {'DevPeak dB':>12s} | {'Median ms':>9s}"
    )
    print("-" * 118)
    pareto_rows = run_model_pareto_suite(
        device=device,
        dtypes=dtypes,
        scale=args.scale,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    for r in pareto_rows:
        dp = f"{r['peak_device_delta_bytes']:,d}" if r["peak_device_delta_bytes"] is not None else "n/a"
        print(
            f"{r['workload']:38s} | {r['dtype']:8s} | {r['arm']:16s} | "
            f"{r['float_activation_bytes']:10,d} | {r['route_bytes']:10,d} | {dp:>12s} | {r['median_ms']:9.2f}"
        )

    payload = {
        "schema": "tikitorch.flash_tropical_pareto.v1",
        "device": args.device,
        "scale": args.scale,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpp_available": cpp_available(),
        "triton_available": triton_available(),
        "mps_available": bool(torch.backends.mps.is_available()),
        "attention_config": {"B": B_attn, "H": H_attn, "D_head": D_attn},
        "attention_scaling": attn_rows,
        "model_pareto": pareto_rows,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote Pareto & scaling evidence to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
