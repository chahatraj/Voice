"""Custom Triton GPU kernels for fused audio preprocessing and APCG flow-matching.

All kernels have exact PyTorch fallback implementations selected explicitly via
``HAS_TRITON and tensor.is_cuda`` so CPU, macOS, and Colab environments stay
bit-compatible within floating-point tolerance without silent failures.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _rms_norm_limit_kernel(
        x_ptr,
        out_ptr,
        stride_b,
        num_samples,
        target_rms,
        peak_limit,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Fused two-pass reduction + soft-limit scaling per utterance in SRAM."""
        row = tl.program_id(0)
        row_start = row * stride_b

        # Pass 1: accumulate sum of squares across the utterance.
        sq_sum = tl.zeros((), dtype=tl.float32)
        for offset in range(0, num_samples, BLOCK_SIZE):
            idx = offset + tl.arange(0, BLOCK_SIZE)
            mask = idx < num_samples
            val = tl.load(x_ptr + row_start + idx, mask=mask, other=0.0).to(tl.float32)
            sq_sum += tl.sum(val * val, axis=0)

        rms = tl.sqrt(sq_sum / tl.maximum(num_samples.to(tl.float32), 1.0) + eps)
        gain = target_rms / rms
        inv_peak = 1.0 / peak_limit

        # Pass 2: apply gain and smooth tanh soft peak limiting in a single write.
        for offset in range(0, num_samples, BLOCK_SIZE):
            idx = offset + tl.arange(0, BLOCK_SIZE)
            mask = idx < num_samples
            val = tl.load(x_ptr + row_start + idx, mask=mask, other=0.0).to(tl.float32)
            scaled = val * gain
            # Fast exact tanh via exp(-2|u|) for numerical stability.
            u = scaled * inv_peak
            abs_u = tl.abs(u)
            e = tl.exp(-2.0 * abs_u)
            tanh_u = tl.where(u >= 0.0, (1.0 - e) / (1.0 + e), (e - 1.0) / (1.0 + e))
            limited = peak_limit * tanh_u
            tl.store(out_ptr + row_start + idx, limited, mask=mask)

    @triton.jit
    def _power_to_log_mel_kernel(
        spec_ptr,
        fb_ptr,
        out_ptr,
        B,
        F,
        T,
        M,
        stride_sb,
        stride_sf,
        stride_st,
        stride_fm,
        stride_ff,
        stride_ob,
        stride_om,
        stride_ot,
        floor_val,
        BLOCK_M: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        """Fused power-spectrum -> Mel filterbank -> log compression kernel."""
        pid_m = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        acc = tl.zeros((BLOCK_M, BLOCK_T), dtype=tl.float32)

        for f_start in range(0, F, BLOCK_F):
            offs_f = f_start + tl.arange(0, BLOCK_F)
            fb_mask = (offs_m[:, None] < M) & (offs_f[None, :] < F)
            fb = tl.load(
                fb_ptr + offs_m[:, None] * stride_fm + offs_f[None, :] * stride_ff,
                mask=fb_mask,
                other=0.0,
            ).to(tl.float32)

            sp_mask = (offs_f[:, None] < F) & (offs_t[None, :] < T)
            sp = tl.load(
                spec_ptr
                + pid_b * stride_sb
                + offs_f[:, None] * stride_sf
                + offs_t[None, :] * stride_st,
                mask=sp_mask,
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(fb, sp, input_precision="ieee")

        log_mel = tl.log(tl.maximum(acc, floor_val))
        out_mask = (offs_m[:, None] < M) & (offs_t[None, :] < T)
        tl.store(
            out_ptr
            + pid_b * stride_ob
            + offs_m[:, None] * stride_om
            + offs_t[None, :] * stride_ot,
            log_mel,
            mask=out_mask,
        )

    @triton.jit
    def _apcg_velocity_euler_kernel(
        x_ptr,
        v_uncond_ptr,
        v_l1_ptr,
        v_nat_ptr,
        out_ptr,
        n_elements,
        w_cfg,
        alpha,
        dt,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Fused APCG flow-matching ODE velocity combination + Euler step."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v_u = tl.load(v_uncond_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v_l1 = tl.load(v_l1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v_n = tl.load(v_nat_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        v_guided = v_u + w_cfg * (v_l1 - v_u) + alpha * (v_l1 - v_n)
        x_next = x + dt * v_guided
        tl.store(out_ptr + offs, x_next, mask=mask)


def rms_normalize_and_limit(
    waveforms: torch.Tensor,
    target_rms: float = 0.1,
    peak_limit: float = 0.98,
    eps: float = 1e-8,
    use_triton: bool = True,
) -> torch.Tensor:
    """RMS-normalizes a batch of waveforms and applies smooth tanh peak limiting.

    Args:
        waveforms: Tensor of shape ``[T]`` or ``[B, T]``.
        target_rms: Desired root-mean-square amplitude (linear scale).
        peak_limit: Soft-clip ceiling in ``(0, 1]``.
        eps: Numerical floor inside square root.
        use_triton: Whether to dispatch to the fused Triton CUDA kernel when available.

    Returns:
        Normalized float32 tensor with the same shape as ``waveforms``.
    """
    if target_rms <= 0 or peak_limit <= 0:
        raise ValueError("target_rms and peak_limit must be strictly positive.")

    squeeze = waveforms.ndim == 1
    x = waveforms.unsqueeze(0) if squeeze else waveforms
    if x.ndim != 2:
        raise ValueError(
            f"Expected 1D or 2D waveform tensor, got shape {tuple(waveforms.shape)}."
        )

    x_contig = x.contiguous()
    if use_triton and HAS_TRITON and x_contig.is_cuda:
        out = torch.empty_like(x_contig, dtype=torch.float32)
        batch_size, num_samples = x_contig.shape
        block_size = min(4096, triton.next_power_of_2(max(num_samples, 64)))
        _rms_norm_limit_kernel[(batch_size,)](
            x_contig,
            out,
            x_contig.stride(0),
            num_samples,
            float(target_rms),
            float(peak_limit),
            float(eps),
            BLOCK_SIZE=block_size,
        )
    else:
        xf = x_contig.to(torch.float32)
        rms = torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
        scaled = xf * (target_rms / rms)
        out = peak_limit * torch.tanh(scaled / peak_limit)

    return out.squeeze(0) if squeeze else out


def power_to_log_mel(
    power_spec: torch.Tensor,
    mel_filterbank: torch.Tensor,
    floor_val: float = 1e-10,
    normalize_utterance: bool = False,
    use_triton: bool = True,
) -> torch.Tensor:
    """Projects power spectrograms to log-Mel features in one fused pass.

    Args:
        power_spec: Tensor of shape ``[B, F, T]`` (non-negative power spectrum).
        mel_filterbank: Tensor of shape ``[M, F]`` Mel filterbank matrix.
        floor_val: Positive floor applied before ``log``.
        normalize_utterance: If True, applies per-utterance zero-mean unit-variance norm.
        use_triton: Whether to dispatch to the fused Triton CUDA kernel when available.

    Returns:
        Log-Mel spectrogram tensor of shape ``[B, M, T]`` (float32).
    """
    if power_spec.ndim != 3 or mel_filterbank.ndim != 2:
        raise ValueError(
            f"Expected power_spec [B, F, T] and mel_filterbank [M, F]; got "
            f"{tuple(power_spec.shape)} and {tuple(mel_filterbank.shape)}."
        )
    batch_size, n_freq, n_frames = power_spec.shape
    n_mels, fb_freq = mel_filterbank.shape
    if n_freq != fb_freq:
        raise ValueError(f"Frequency dimension mismatch: {n_freq} vs {fb_freq}.")

    spec_c = power_spec.contiguous()
    fb_c = mel_filterbank.contiguous()

    if (
        use_triton
        and HAS_TRITON
        and spec_c.is_cuda
        and fb_c.is_cuda
        and n_mels >= 16
        and n_frames >= 16
        and n_freq >= 16
    ):
        out = torch.empty(
            (batch_size, n_mels, n_frames), device=spec_c.device, dtype=torch.float32
        )
        block_m, block_t, block_f = 32, 32, 32
        grid = (
            triton.cdiv(n_mels, block_m),
            triton.cdiv(n_frames, block_t),
            batch_size,
        )
        _power_to_log_mel_kernel[grid](
            spec_c,
            fb_c,
            out,
            batch_size,
            n_freq,
            n_frames,
            n_mels,
            spec_c.stride(0),
            spec_c.stride(1),
            spec_c.stride(2),
            fb_c.stride(0),
            fb_c.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            float(floor_val),
            BLOCK_M=block_m,
            BLOCK_T=block_t,
            BLOCK_F=block_f,
        )
    else:
        mel = torch.matmul(fb_c.to(torch.float32), spec_c.to(torch.float32))
        out = torch.log(torch.clamp(mel, min=floor_val))

    if normalize_utterance:
        mean = out.mean(dim=(-2, -1), keepdim=True)
        std = out.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1e-5)
        out = (out - mean) / std
    return out


def apcg_velocity_euler_step(
    x_t: torch.Tensor,
    v_uncond: torch.Tensor,
    v_l1: torch.Tensor,
    v_native: torch.Tensor,
    w_cfg: float,
    alpha: float,
    dt: float,
    use_triton: bool = True,
) -> torch.Tensor:
    """Computes one fused APCG-guided flow-matching Euler step.

    Implements:
        v_out = v_uncond + w_cfg * (v_l1 - v_uncond) + alpha * (v_l1 - v_native)
        x_next = x_t + dt * v_out

    When ``alpha == 0``, this reduces identically to standard Classifier-Free Guidance.
    Positive ``alpha > 0`` amplifies the L1-vs-native phonological residual velocity
    to counteract zero-shot TTS accent laundering; negative ``alpha < 0`` reproduces
    accent removal (AAG).

    Args:
        x_t: Current noisy acoustic latent tensor of arbitrary shape.
        v_uncond: Unconditional velocity estimate matching ``x_t.shape``.
        v_l1: L1-reference-conditioned velocity estimate matching ``x_t.shape``.
        v_native: Matched-native-reference velocity estimate matching ``x_t.shape``.
        w_cfg: Standard classifier-free guidance weight.
        alpha: APCG accent-preservation guidance weight.
        dt: ODE integration step size.
        use_triton: Whether to dispatch to the fused Triton CUDA kernel when available.

    Returns:
        Updated latent tensor ``x_{t+dt}`` in the dtype of ``x_t``.
    """
    if not (x_t.shape == v_uncond.shape == v_l1.shape == v_native.shape):
        raise ValueError("All APCG tensors must have identical shapes.")

    orig_dtype = x_t.dtype
    if use_triton and HAS_TRITON and x_t.is_cuda:
        x_c = x_t.contiguous()
        vu_c = v_uncond.contiguous()
        vl_c = v_l1.contiguous()
        vn_c = v_native.contiguous()
        out = torch.empty_like(x_c, dtype=torch.float32)
        n_elements = x_c.numel()
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _apcg_velocity_euler_kernel[grid](
            x_c,
            vu_c,
            vl_c,
            vn_c,
            out,
            n_elements,
            float(w_cfg),
            float(alpha),
            float(dt),
            BLOCK_SIZE=block_size,
        )
        return out.to(orig_dtype)

    v_guided = (
        v_uncond.to(torch.float32)
        + float(w_cfg) * (v_l1.to(torch.float32) - v_uncond.to(torch.float32))
        + float(alpha) * (v_l1.to(torch.float32) - v_native.to(torch.float32))
    )
    return (x_t.to(torch.float32) + float(dt) * v_guided).to(orig_dtype)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Builds a standard Slaney-normalized triangular Mel filterbank ``[M, F]``."""
    f_hi = float(f_max if f_max is not None else sample_rate / 2.0)
    n_freqs = n_fft // 2 + 1

    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    m_min = _hz_to_mel(f_min)
    m_max = _hz_to_mel(f_hi)
    m_pts = torch.linspace(m_min, m_max, n_mels + 2, dtype=torch.float32)
    hz_pts = torch.tensor([_mel_to_hz(float(m)) for m in m_pts], dtype=torch.float32)
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=torch.float32)

    fb = torch.zeros((n_mels, n_freqs), dtype=torch.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        left_slope = (fft_freqs - f_left) / torch.clamp(f_center - f_left, min=1e-6)
        right_slope = (f_right - fft_freqs) / torch.clamp(f_right - f_center, min=1e-6)
        fb[m] = torch.clamp(torch.minimum(left_slope, right_slope), min=0.0)
        enorm = 2.0 / torch.clamp(f_right - f_left, min=1e-6)
        fb[m] *= enorm

    return fb.to(device)
