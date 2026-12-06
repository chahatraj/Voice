#!/usr/bin/env python3
"""Microbenchmark comparing custom Triton kernels against eager PyTorch baselines.

Run on a GPU Slurm node:
    srun -p gpuq --qos=gpu --gres=gpu:3g.40gb:1 --mem=12G -t 00:15:00 \
        bash -lc 'source src/env.sh && python scripts/bench_kernels.py'
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from voice.kernels import (
    HAS_TRITON,
    apcg_velocity_euler_step,
    batched_cosine_similarity,
    build_mel_filterbank,
    power_to_log_mel,
    rms_normalize_and_limit,
)


def _time_fn(fn, warmup: int = 10, iters: int = 50, is_cuda: bool = False) -> float:
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def run_benchmarks(device_str: str = "auto", iters: int = 50) -> dict[str, object]:
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else device_str
    )
    is_cuda = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(device) if is_cuda else "cpu"

    results: dict[str, object] = {
        "device": str(device),
        "gpu_name": gpu_name,
        "has_triton": HAS_TRITON,
        "kernels": {},
    }

    # 1. RMS Normalize + Soft Peak Limiter [32 x 160000] (~10s @ 16kHz)
    wavs = torch.randn((32, 160000), device=device, dtype=torch.float32)
    t_pt = _time_fn(
        lambda: rms_normalize_and_limit(wavs, use_triton=False),
        iters=iters,
        is_cuda=is_cuda,
    )
    t_tr = _time_fn(
        lambda: rms_normalize_and_limit(wavs, use_triton=True),
        iters=iters,
        is_cuda=is_cuda,
    )
    max_diff = float(
        (
            rms_normalize_and_limit(wavs, use_triton=False)
            - rms_normalize_and_limit(wavs, use_triton=True)
        )
        .abs()
        .max()
        .item()
    )
    results["kernels"]["rms_normalize_and_limit"] = {
        "shape": [32, 160000],
        "pytorch_ms": round(t_pt, 4),
        "triton_ms": round(t_tr, 4),
        "speedup": round(t_pt / max(t_tr, 1e-9), 2),
        "max_abs_diff": max_diff,
    }

    # 2. Power Spectrum -> Log-Mel [32, 201, 1000] -> [32, 80, 1000]
    spec = torch.rand((32, 201, 1000), device=device, dtype=torch.float32) + 1e-4
    fb = build_mel_filterbank(n_fft=400, n_mels=80, device=device)
    t_pt = _time_fn(
        lambda: power_to_log_mel(spec, fb, use_triton=False),
        iters=iters,
        is_cuda=is_cuda,
    )
    t_tr = _time_fn(
        lambda: power_to_log_mel(spec, fb, use_triton=True),
        iters=iters,
        is_cuda=is_cuda,
    )
    max_diff = float(
        (
            power_to_log_mel(spec, fb, use_triton=False)
            - power_to_log_mel(spec, fb, use_triton=True)
        )
        .abs()
        .max()
        .item()
    )
    results["kernels"]["power_to_log_mel"] = {
        "shape": [32, 201, 1000],
        "pytorch_ms": round(t_pt, 4),
        "triton_ms": round(t_tr, 4),
        "speedup": round(t_pt / max(t_tr, 1e-9), 2),
        "max_abs_diff": max_diff,
    }

    # 3. Fused APCG Flow-Matching Euler Step [16, 1024, 100]
    x_t = torch.randn((16, 1024, 100), device=device, dtype=torch.float32)
    v_u = torch.randn_like(x_t)
    v_l1 = torch.randn_like(x_t)
    v_n = torch.randn_like(x_t)
    t_pt = _time_fn(
        lambda: apcg_velocity_euler_step(
            x_t, v_u, v_l1, v_n, 2.0, 0.75, 1.0 / 32, use_triton=False
        ),
        iters=iters,
        is_cuda=is_cuda,
    )
    t_tr = _time_fn(
        lambda: apcg_velocity_euler_step(
            x_t, v_u, v_l1, v_n, 2.0, 0.75, 1.0 / 32, use_triton=True
        ),
        iters=iters,
        is_cuda=is_cuda,
    )
    max_diff = float(
        (
            apcg_velocity_euler_step(
                x_t, v_u, v_l1, v_n, 2.0, 0.75, 1.0 / 32, use_triton=False
            )
            - apcg_velocity_euler_step(
                x_t, v_u, v_l1, v_n, 2.0, 0.75, 1.0 / 32, use_triton=True
            )
        )
        .abs()
        .max()
        .item()
    )
    results["kernels"]["apcg_velocity_euler_step"] = {
        "shape": [16, 1024, 100],
        "pytorch_ms": round(t_pt, 4),
        "triton_ms": round(t_tr, 4),
        "speedup": round(t_pt / max(t_tr, 1e-9), 2),
        "max_abs_diff": max_diff,
    }

    # 4. Batched Cosine Similarity [512, 192] x [512, 192]
    a = torch.randn((512, 192), device=device, dtype=torch.float32)
    b = torch.randn((512, 192), device=device, dtype=torch.float32)
    t_pt = _time_fn(
        lambda: batched_cosine_similarity(a, b, use_triton=False),
        iters=iters,
        is_cuda=is_cuda,
    )
    t_tr = _time_fn(
        lambda: batched_cosine_similarity(a, b, use_triton=True),
        iters=iters,
        is_cuda=is_cuda,
    )
    max_diff = float(
        (
            batched_cosine_similarity(a, b, use_triton=False)
            - batched_cosine_similarity(a, b, use_triton=True)
        )
        .abs()
        .max()
        .item()
    )
    results["kernels"]["batched_cosine_similarity"] = {
        "shape": [512, 192],
        "pytorch_ms": round(t_pt, 4),
        "triton_ms": round(t_tr, 4),
        "speedup": round(t_pt / max(t_tr, 1e-9), 2),
        "max_abs_diff": max_diff,
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Triton vs PyTorch audio/metric kernels."
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    res = run_benchmarks(device_str=args.device, iters=args.iters)
    print(json.dumps(res, indent=2))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
