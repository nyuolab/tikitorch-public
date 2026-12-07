"""Multi-architecture benchmark for composable route-sufficient autodiff.

Measures exact PyTorch autograd saved-tensor bytes (``measure_saved_tensors``),
wall-clock step latency, and (on CUDA) peak allocated device memory across
four distinct hard-routed tropical architectures:

* ``MorphSSM`` (causal morphological sequence model)
* ``TropicalMLP`` (alternating min/max feedforward network)
* ``TropicalCNN`` (morphological 2D CNN with route-sufficient pooling)
* ``TropicalTransformer`` (hard tropical attention + FFN)

Compares storage modes (``int64``, ``compact``, ``packed``) and execution
backends (pure-PyTorch reference vs. native C++17 CPU or Triton CUDA).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn.functional as F

import tikitorch as tt
from tikitorch.autodiff import measure_saved_tensors, route_storage
from tikitorch.backend.cpp_backend import cpp_available
from tikitorch.backend.triton_backend import triton_available


@contextmanager
def _backend_env(disable_cpp: bool):
    prev = os.environ.get("TIKITORCH_NO_CPP")
    if disable_cpp:
        os.environ["TIKITORCH_NO_CPP"] = "1"
    else:
        os.environ.pop("TIKITORCH_NO_CPP", None)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("TIKITORCH_NO_CPP", None)
        else:
            os.environ["TIKITORCH_NO_CPP"] = prev


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def build_workloads(device: torch.device, scale: str = "standard"):
    torch.manual_seed(0)
    if scale == "small":
        morph = tt.models.MorphSSM(
            d_model=64, n_layers=2, kernel_size=5, vocab_size=38,
            task_type="lm", dropout=0.0, tau=0.0, use_soft=False,
        )
        mlp = tt.models.TropicalMLP(
            d_model=128, n_layers=4, input_dim=64, num_classes=10,
            use_softmin=False, dropout=0.0,
        )
        cnn = tt.models.TropicalCNN(in_channels=1, num_classes=10, channels=(16, 32))
        xformer = tt.models.TropicalTransformer(
            d_model=64, n_heads=4, n_layers=2, d_ff=128,
            dropout=0.0, tau=0.0, task_type="lm", vocab_size=38,
        )
        specs = [
            ("MorphSSM(D=64,L=2,B=2,T=96)", morph, torch.randint(0, 38, (2, 96)), torch.randint(0, 38, (2, 96)), "lm"),
            ("TropicalMLP(D=128,L=4,B=32)", mlp, torch.rand(32, 64), torch.randint(0, 10, (32,)), "cls"),
            ("TropicalCNN(C=16/32,B=8,16x16)", cnn, torch.rand(8, 1, 16, 16), torch.randint(0, 10, (8,)), "cls"),
            ("TropicalTransformer(D=64,L=2,B=2,T=32)", xformer, torch.randint(0, 38, (2, 32)), torch.randint(0, 38, (2, 32)), "lm"),
        ]
    else:
        morph = tt.models.MorphSSM(
            d_model=128, n_layers=4, kernel_size=7, vocab_size=38,
            task_type="lm", dropout=0.0, tau=0.0, use_soft=False,
        )
        mlp = tt.models.TropicalMLP(
            d_model=256, n_layers=4, input_dim=64, num_classes=10,
            use_softmin=False, dropout=0.0,
        )
        cnn = tt.models.TropicalCNN(in_channels=1, num_classes=10, channels=(16, 32))
        xformer = tt.models.TropicalTransformer(
            d_model=64, n_heads=4, n_layers=2, d_ff=128,
            dropout=0.0, tau=0.0, task_type="lm", vocab_size=38,
        )
        specs = [
            ("MorphSSM(D=128,L=4,B=4,T=96)", morph, torch.randint(0, 38, (4, 96)), torch.randint(0, 38, (4, 96)), "lm"),
            ("TropicalMLP(D=256,L=4,B=32)", mlp, torch.rand(32, 64), torch.randint(0, 10, (32,)), "cls"),
            ("TropicalCNN(C=16/32,B=8,16x16)", cnn, torch.rand(8, 1, 16, 16), torch.randint(0, 10, (8,)), "cls"),
            ("TropicalTransformer(D=64,L=2,B=2,T=32)", xformer, torch.randint(0, 38, (2, 32)), torch.randint(0, 38, (2, 32)), "lm"),
        ]

    ready = []
    for name, model, x, y, kind in specs:
        model.set_tau(0)
        model = model.to(device)
        ready.append((name, model, x.to(device), y.to(device), kind))
    return ready


def measure_cell(model, x, y, kind: str, mode: str, *, disable_cpp: bool, warmup: int, repeats: int):
    device = x.device
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)

    def run_step():
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = (
            F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            if kind == "lm"
            else F.cross_entropy(logits, y)
        )
        loss.backward()
        opt.step()

    with _backend_env(disable_cpp), route_storage(mode):
        # 1. Exact saved-tensor accounting (untimed)
        opt.zero_grad(set_to_none=True)
        with measure_saved_tensors(model) as mem:
            logits = model(x)
            logits.sum().backward()
        opt.zero_grad(set_to_none=True)

        # 2. Warmup + timed steps
        for _ in range(warmup):
            run_step()
        _sync(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        times_ms = []
        for _ in range(repeats):
            _sync(device)
            t0 = time.perf_counter()
            run_step()
            _sync(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_cuda_bytes = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        )

    return {
        "mode": mode,
        "backend": "pytorch_ref" if disable_cpp else ("triton_cuda" if device.type == "cuda" and triton_available() else ("cpp_cpu" if device.type == "cpu" and cpp_available() else "pytorch_ref")),
        "route_bytes": mem["route_bytes"],
        "float_activation_bytes": mem["float_activation_bytes"],
        "median_ms": round(statistics.median(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
        "peak_cuda_bytes": peak_cuda_bytes,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--scale", default="standard", choices=("small", "standard"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    workloads = build_workloads(device, scale=args.scale)
    rows = []
    print(f"{'Model':38s} | {'Backend':11s} | {'Mode':7s} | {'FloatAct':8s} | {'Route B':>10s} | {'Median ms':>9s}")
    print("-" * 98)
    for name, model, x, y, kind in workloads:
        arms = [("int64", True), ("compact", False), ("packed", False)]
        if device.type == "cpu" and cpp_available():
            arms.insert(1, ("packed", True))
        for mode, disable_cpp in arms:
            res = measure_cell(
                model, x, y, kind, mode,
                disable_cpp=disable_cpp, warmup=args.warmup, repeats=args.repeats,
            )
            res["model"] = name
            rows.append(res)
            print(
                f"{name:38s} | {res['backend']:11s} | {mode:7s} | "
                f"{res['float_activation_bytes']:6d} B | {res['route_bytes']:10,d} | {res['median_ms']:9.2f}"
            )

    payload = {
        "schema": "tikitorch.composable_benchmark.v1",
        "device": args.device,
        "scale": args.scale,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpp_available": cpp_available(),
        "triton_available": triton_available(),
        "rows": rows,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote benchmark record to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
