"""Tests for custom Triton kernels and their PyTorch fallbacks."""

from __future__ import annotations

import pytest
import torch

from voice.kernels import (
    HAS_TRITON,
    apcg_velocity_euler_step,
    batched_cosine_similarity,
    build_mel_filterbank,
    power_to_log_mel,
    rms_normalize_and_limit,
)
from voice.models.tts import run_apcg_flow_matching_loop


def test_rms_normalize_and_limit_cpu_invariants() -> None:
    torch.manual_seed(0)
    wav = torch.randn((4, 8000), dtype=torch.float32) * 5.0
    out = rms_normalize_and_limit(
        wav, target_rms=0.1, peak_limit=0.95, use_triton=False
    )
    assert out.shape == wav.shape
    assert torch.isfinite(out).all()
    assert float(out.abs().max().item()) <= 0.95 + 1e-5
    # Verify 1D convenience wrapper matches 2D.
    out_1d = rms_normalize_and_limit(
        wav[0], target_rms=0.1, peak_limit=0.95, use_triton=False
    )
    assert torch.allclose(out[0], out_1d, atol=1e-6)


def test_power_to_log_mel_shape_and_norm() -> None:
    fb = build_mel_filterbank(sample_rate=16000, n_fft=400, n_mels=80)
    assert fb.shape == (80, 201)
    spec = torch.rand((2, 201, 64), dtype=torch.float32) + 1e-4
    lm = power_to_log_mel(spec, fb, normalize_utterance=True, use_triton=False)
    assert lm.shape == (2, 80, 64)
    assert torch.allclose(lm.mean(dim=(-2, -1)), torch.zeros(2), atol=1e-4)


def test_apcg_reduces_to_cfg_at_alpha_zero() -> None:
    torch.manual_seed(7)
    x = torch.randn((2, 32, 16))
    v_u = torch.randn_like(x)
    v_l1 = torch.randn_like(x)
    v_nat = torch.randn_like(x)
    step_apcg = apcg_velocity_euler_step(
        x, v_u, v_l1, v_nat, w_cfg=2.0, alpha=0.0, dt=0.1, use_triton=False
    )
    expected = x + 0.1 * (v_u + 2.0 * (v_l1 - v_u))
    assert torch.allclose(step_apcg, expected, atol=1e-6)


def test_apcg_flow_matching_loop_sign_direction() -> None:
    def linear_vel(x_t: torch.Tensor, t: float, cond: torch.Tensor) -> torch.Tensor:
        return cond - 0.1 * x_t

    x0 = torch.zeros((1, 8))
    c_u = torch.zeros((1, 8))
    c_nat = torch.ones((1, 8))
    c_l1 = torch.full((1, 8), 2.0)

    out_cfg = run_apcg_flow_matching_loop(
        linear_vel,
        x0,
        c_l1,
        c_nat,
        c_u,
        nfe_steps=8,
        w_cfg=1.5,
        alpha=0.0,
        use_triton=False,
    )
    out_pos = run_apcg_flow_matching_loop(
        linear_vel,
        x0,
        c_l1,
        c_nat,
        c_u,
        nfe_steps=8,
        w_cfg=1.5,
        alpha=0.8,
        use_triton=False,
    )
    out_neg = run_apcg_flow_matching_loop(
        linear_vel,
        x0,
        c_l1,
        c_nat,
        c_u,
        nfe_steps=8,
        w_cfg=1.5,
        alpha=-0.8,
        use_triton=False,
    )
    assert float(out_pos.mean()) > float(out_cfg.mean()) > float(out_neg.mean())


def test_batched_cosine_similarity_bounds() -> None:
    torch.manual_seed(1)
    a = torch.randn((12, 64))
    sim = batched_cosine_similarity(a, a, use_triton=False)
    assert sim.shape == (12, 12)
    assert torch.allclose(torch.diag(sim), torch.ones(12), atol=1e-5)
    assert float(sim.min()) >= -1.0001 and float(sim.max()) <= 1.0001


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()), reason="Requires CUDA + Triton"
)
def test_triton_cuda_numerical_parity() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")

    wav = torch.randn((8, 16000), device=device, dtype=torch.float32)
    assert torch.allclose(
        rms_normalize_and_limit(wav, use_triton=False),
        rms_normalize_and_limit(wav, use_triton=True),
        atol=1e-4,
    )

    spec = torch.rand((4, 201, 128), device=device, dtype=torch.float32) + 1e-4
    fb = build_mel_filterbank(n_fft=400, n_mels=80, device=device)
    assert torch.allclose(
        power_to_log_mel(spec, fb, use_triton=False),
        power_to_log_mel(spec, fb, use_triton=True),
        atol=1e-3,
    )

    x = torch.randn((4, 128, 64), device=device, dtype=torch.float32)
    vu, vl, vn = torch.randn_like(x), torch.randn_like(x), torch.randn_like(x)
    assert torch.allclose(
        apcg_velocity_euler_step(x, vu, vl, vn, 2.0, 0.75, 0.03125, use_triton=False),
        apcg_velocity_euler_step(x, vu, vl, vn, 2.0, 0.75, 0.03125, use_triton=True),
        atol=1e-5,
    )

    a = torch.randn((64, 192), device=device, dtype=torch.float32)
    b = torch.randn((48, 192), device=device, dtype=torch.float32)
    assert torch.allclose(
        batched_cosine_similarity(a, b, use_triton=False),
        batched_cosine_similarity(a, b, use_triton=True),
        atol=1e-3,
    )
