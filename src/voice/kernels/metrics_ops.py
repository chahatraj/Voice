"""Custom Triton GPU kernels for fused speaker timbre and accent distance metrics."""

from __future__ import annotations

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
    def _l2_row_norm_kernel(
        x_ptr,
        norm_ptr,
        stride_n,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        sq = tl.zeros((), dtype=tl.float32)
        for d_start in range(0, D, BLOCK_D):
            offs = d_start + tl.arange(0, BLOCK_D)
            mask = offs < D
            val = tl.load(x_ptr + row * stride_n + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            sq += tl.sum(val * val, axis=0)
        tl.store(norm_ptr + row, tl.sqrt(sq + eps))

    @triton.jit
    def _fused_cosine_matrix_kernel(
        a_ptr,
        b_ptr,
        norm_a_ptr,
        norm_b_ptr,
        out_ptr,
        N,
        M,
        D,
        stride_an,
        stride_ad,
        stride_bm,
        stride_bd,
        stride_on,
        stride_om,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Computes tiled cosine similarity matrix ``(A @ B^T) / (||A|| ||B||^T)``."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

        for d_start in range(0, D, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            a_mask = (offs_n[:, None] < N) & (offs_d[None, :] < D)
            b_mask = (offs_m[:, None] < M) & (offs_d[None, :] < D)
            a = tl.load(
                a_ptr + offs_n[:, None] * stride_an + offs_d[None, :] * stride_ad,
                mask=a_mask,
                other=0.0,
            ).to(tl.float32)
            b = tl.load(
                b_ptr + offs_m[:, None] * stride_bm + offs_d[None, :] * stride_bd,
                mask=b_mask,
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(a, tl.trans(b), input_precision="ieee")

        na = tl.load(norm_a_ptr + offs_n, mask=offs_n < N, other=1.0)
        nb = tl.load(norm_b_ptr + offs_m, mask=offs_m < M, other=1.0)
        cos = acc / (na[:, None] * nb[None, :])
        cos = tl.maximum(tl.minimum(cos, 1.0), -1.0)

        out_mask = (offs_n[:, None] < N) & (offs_m[None, :] < M)
        tl.store(
            out_ptr + offs_n[:, None] * stride_on + offs_m[None, :] * stride_om,
            cos,
            mask=out_mask,
        )


def batched_cosine_similarity(
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-8,
    use_triton: bool = True,
) -> torch.Tensor:
    """Computes pairwise cosine similarity between row embeddings ``A [N, D]`` and ``B [M, D]``.

    Args:
        a: Embedding matrix of shape ``[N, D]``.
        b: Embedding matrix of shape ``[M, D]``.
        eps: Numerical floor for zero-norm safety.
        use_triton: Whether to dispatch to the fused Triton CUDA kernel when available.

    Returns:
        Cosine similarity matrix of shape ``[N, M]`` in ``[-1, 1]`` (float32).
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(
            f"Expected 2D matrices with matching embedding dim; got {tuple(a.shape)} and {tuple(b.shape)}."
        )
    a_c = a.contiguous()
    b_c = b.contiguous()
    n, d = a_c.shape
    m = b_c.shape[0]

    if use_triton and HAS_TRITON and a_c.is_cuda and b_c.is_cuda and d >= 16:
        norm_a = torch.empty((n,), device=a_c.device, dtype=torch.float32)
        norm_b = torch.empty((m,), device=b_c.device, dtype=torch.float32)
        block_norm = min(1024, triton.next_power_of_2(max(d, 32)))
        _l2_row_norm_kernel[(n,)](
            a_c, norm_a, a_c.stride(0), d, float(eps), BLOCK_D=block_norm
        )
        _l2_row_norm_kernel[(m,)](
            b_c, norm_b, b_c.stride(0), d, float(eps), BLOCK_D=block_norm
        )

        out = torch.empty((n, m), device=a_c.device, dtype=torch.float32)
        block_n, block_m, block_d = 32, 32, 32
        grid = (triton.cdiv(n, block_n), triton.cdiv(m, block_m))
        _fused_cosine_matrix_kernel[grid](
            a_c,
            b_c,
            norm_a,
            norm_b,
            out,
            n,
            m,
            d,
            a_c.stride(0),
            a_c.stride(1),
            b_c.stride(0),
            b_c.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_N=block_n,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
        )
        return out

    af = a_c.to(torch.float32)
    bf = b_c.to(torch.float32)
    na = torch.sqrt(torch.sum(af * af, dim=-1, keepdim=True) + eps)
    nb = torch.sqrt(torch.sum(bf * bf, dim=-1, keepdim=True) + eps)
    return torch.clamp((af / na) @ (bf / nb).T, min=-1.0, max=1.0)
