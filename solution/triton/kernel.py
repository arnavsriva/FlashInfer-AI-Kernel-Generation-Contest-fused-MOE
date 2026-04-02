"""
Fused MoE Triton Kernel — DeepSeek-V3/R1
Track: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048

Architecture:
  - FP8 (float8_e4m3fn) block-scale quantization (block size = 128)
  - DeepSeek no-aux routing: sigmoid → group scoring → top-4 groups → global top-8
  - Two GEMMs per expert with SwiGLU activation between them
  - Destination-passing-style (DPS): output tensor is a parameter

Function signature matches the definition:
  routing_logits    [T, 256]       float32
  routing_bias      [256]          bfloat16
  hidden_states     [T, 7168]      float8_e4m3fn
  hidden_states_scale [56, T]      float32
  gemm1_weights     [32, 4096, 7168] float8_e4m3fn
  gemm1_weights_scale [32, 32, 56]  float32
  gemm2_weights     [32, 7168, 2048] float8_e4m3fn
  gemm2_weights_scale [32, 56, 16]  float32
  local_expert_offset               int32
  routed_scaling_factor             float32
  output            [T, 7168]      bfloat16  ← written in-place
"""

import torch
import triton
import triton.language as tl


# ── GEMM1 + SwiGLU ─────────────────────────────────────────────────────────────
# Computes: C[m, i] = silu(A @ W_gate.T)[m,i] * (A @ W_up.T)[m,i]
#   A      : [Tk, H]     float8_e4m3fn  (selected tokens, contiguous)
#   A_scale: [H//128, T] float32        (original-token indexed via tidx)
#   W      : [2I, H]     float8_e4m3fn  (gemm1_weights[le])
#   W_scale: [2I//128, H//128] float32  (gemm1_weights_scale[le])
#   C      : [Tk, I]     float32        (output, SwiGLU result)
#
# BLOCK_K must equal 128 to match the FP8 quantization block size.
# ────────────────────────────────────────────────────────────────────────────────
@triton.jit
def _gemm1_swiglu_kernel(
    A_ptr, stride_Am, stride_Ak,
    Asc_ptr, stride_Ascb, stride_Asct,
    W_ptr, stride_Wn, stride_Wk,
    Wsc_ptr, stride_Wscn, stride_Wsck,
    tidx_ptr,
    C_ptr, stride_Cm, stride_Ci,
    Tk, H, I,
    BLOCK_M: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_i = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_m = offs_m < Tk
    mask_i = offs_i < I

    tidx = tl.load(tidx_ptr + offs_m, mask=mask_m, other=0)

    acc_g = tl.zeros([BLOCK_M, BLOCK_I], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_I], dtype=tl.float32)

    # Scale block index for the up-projection rows (offset by I in weight matrix)
    # Gate rows: [pid_i * BLOCK_I, pid_i * BLOCK_I + BLOCK_I) → scale block = pid_i
    # Up rows:   [I + pid_i * BLOCK_I, ...)                    → scale block = I//BLOCK_I + pid_i
    up_nb = I // BLOCK_I + pid_i

    for kb in range(tl.cdiv(H, BLOCK_K)):
        offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < H

        # Load A [BLOCK_M, BLOCK_K] fp8 → float32
        A_block = tl.load(
            A_ptr + offs_m[:, None] * stride_Am + offs_k[None, :] * stride_Ak,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)

        # A_scale[kb, tidx]: per-token block scale
        Asc = tl.load(
            Asc_ptr + kb * stride_Ascb + tidx * stride_Asct,
            mask=mask_m,
            other=1.0,
        )
        A_scaled = A_block * Asc[:, None]  # [BLOCK_M, BLOCK_K]

        # Gate weights [BLOCK_I, BLOCK_K]
        Wsc_g = tl.load(Wsc_ptr + pid_i * stride_Wscn + kb * stride_Wsck)
        W_g = tl.load(
            W_ptr + offs_i[:, None] * stride_Wn + offs_k[None, :] * stride_Wk,
            mask=mask_i[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32) * Wsc_g  # [BLOCK_I, BLOCK_K]

        # Up weights [BLOCK_I, BLOCK_K]  (rows I + offs_i in W)
        Wsc_u = tl.load(Wsc_ptr + up_nb * stride_Wscn + kb * stride_Wsck)
        W_u = tl.load(
            W_ptr + (I + offs_i)[:, None] * stride_Wn + offs_k[None, :] * stride_Wk,
            mask=mask_i[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32) * Wsc_u  # [BLOCK_I, BLOCK_K]

        # GEMM: [BLOCK_M, BLOCK_K] @ [BLOCK_K, BLOCK_I]
        acc_g = tl.dot(A_scaled, tl.trans(W_g), acc=acc_g)
        acc_u = tl.dot(A_scaled, tl.trans(W_u), acc=acc_u)

    # SwiGLU: silu(up) * gate  where silu(x) = x * sigmoid(x)
    out = (acc_u * tl.sigmoid(acc_u)) * acc_g  # [BLOCK_M, BLOCK_I]

    tl.store(
        C_ptr + offs_m[:, None] * stride_Cm + offs_i[None, :] * stride_Ci,
        out,
        mask=mask_m[:, None] & mask_i[None, :],
    )


# ── GEMM2 + weighted scatter-add ───────────────────────────────────────────────
# Computes: Out[tidx, :] += rw * (C @ W2.T)
#   C    : [Tk, I]  float32  (SwiGLU output)
#   W2   : [H, I]   float8_e4m3fn
#   W2sc : [H//128, I//128] float32
#   rw   : [Tk]     float32  (routing weight per token)
#   Out  : [T, H]   float32  (accumulated via atomic add)
# ────────────────────────────────────────────────────────────────────────────────
@triton.jit
def _gemm2_accumulate_kernel(
    C_ptr, stride_Cm, stride_Ck,
    W_ptr, stride_Wh, stride_Wk,
    Wsc_ptr, stride_Wschb, stride_Wsckb,
    rw_ptr,
    tidx_ptr,
    Out_ptr, stride_Ot, stride_Oh,
    Tk, I, H,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_m = offs_m < Tk
    mask_h = offs_h < H

    tidx = tl.load(tidx_ptr + offs_m, mask=mask_m, other=0)
    rw = tl.load(rw_ptr + offs_m, mask=mask_m, other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_H], dtype=tl.float32)

    for kb in range(tl.cdiv(I, BLOCK_K)):
        offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < I

        # C [BLOCK_M, BLOCK_K] float32
        C_block = tl.load(
            C_ptr + offs_m[:, None] * stride_Cm + offs_k[None, :] * stride_Ck,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )

        # W2 [BLOCK_H, BLOCK_K] fp8 → float32
        Wsc = tl.load(Wsc_ptr + pid_h * stride_Wschb + kb * stride_Wsckb)
        W_block = tl.load(
            W_ptr + offs_h[:, None] * stride_Wh + offs_k[None, :] * stride_Wk,
            mask=mask_h[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32) * Wsc  # [BLOCK_H, BLOCK_K]

        acc = tl.dot(C_block, tl.trans(W_block), acc=acc)  # [BLOCK_M, BLOCK_H]

    # Apply routing weight and scatter-add to output
    acc = acc * rw[:, None]
    Out_ptrs = Out_ptr + tidx[:, None] * stride_Ot + offs_h[None, :] * stride_Oh
    tl.atomic_add(Out_ptrs, acc, mask=mask_m[:, None] & mask_h[None, :])


# ── Entry point (DPS) ──────────────────────────────────────────────────────────

def kernel(
    routing_logits,        # [T, 256]        float32
    routing_bias,          # [256]            bfloat16
    hidden_states,         # [T, 7168]        float8_e4m3fn
    hidden_states_scale,   # [56, T]          float32
    gemm1_weights,         # [32, 4096, 7168] float8_e4m3fn
    gemm1_weights_scale,   # [32, 32, 56]     float32
    gemm2_weights,         # [32, 7168, 2048] float8_e4m3fn
    gemm2_weights_scale,   # [32, 56, 16]     float32
    local_expert_offset,   # int32 scalar
    routed_scaling_factor, # float32 scalar
    output,                # [T, 7168]        bfloat16  ← DPS
):
    T = routing_logits.shape[0]
    E_global = 256
    E_local  = 32
    H        = 7168
    I_dim    = 2048
    TOP_K    = 8
    N_GROUP  = 8
    TOPK_GROUP = 4
    device = hidden_states.device

    # ── DeepSeek no-aux routing ────────────────────────────────────────────────
    logits = routing_logits.float()                              # [T, E]
    bias   = routing_bias.float()                               # [E]

    s     = torch.sigmoid(logits)                               # [T, E]
    s_wb  = s + bias                                            # [T, E]

    # Group scoring: per-group sum of top-2
    s_wb_g = s_wb.view(T, N_GROUP, E_global // N_GROUP)
    top2, _ = torch.topk(s_wb_g, k=2, dim=2, largest=True, sorted=False)
    grp_scores = top2.sum(dim=2)                                # [T, N_GROUP]

    # Select top-4 groups
    _, grp_idx = torch.topk(grp_scores, k=TOPK_GROUP, dim=1, largest=True, sorted=False)
    grp_mask = torch.zeros_like(grp_scores).scatter_(1, grp_idx, 1.0)
    score_mask = (
        grp_mask.unsqueeze(2)
        .expand_as(s_wb_g)
        .reshape(T, E_global)
    )

    # Global top-8 within selected groups
    neg_inf = torch.finfo(torch.float32).min
    _, topk_idx = torch.topk(
        s_wb.masked_fill(score_mask == 0, neg_inf),
        k=TOP_K, dim=1, largest=True, sorted=False,
    )  # [T, TOP_K]

    # Combination weights: normalize s (no bias), then scale
    M = torch.zeros(T, E_global, device=device, dtype=torch.float32)
    M.scatter_(1, topk_idx, 1.0)
    w = s * M
    w = w / (w.sum(dim=1, keepdim=True) + 1e-20) * float(routed_scaling_factor)  # [T, E]

    # ── Expert computation ─────────────────────────────────────────────────────
    # Float32 accumulation buffer; convert to bfloat16 at the end
    acc = torch.zeros(T, H, device=device, dtype=torch.float32)

    local_start = int(local_expert_offset)

    # Tile sizes — BLOCK_K = 128 matches FP8 quantization block size
    BLOCK_M = 64
    BLOCK_I = 128
    BLOCK_H = 128
    BLOCK_K = 128

    for le in range(E_local):
        ge = local_start + le
        if ge < 0 or ge >= E_global:
            continue

        # Tokens that selected this expert
        sel = (topk_idx == ge).any(dim=1)   # [T] bool
        if not sel.any():
            continue

        tidx_long  = sel.nonzero(as_tuple=False).squeeze(1)   # [Tk] int64
        tidx_i32   = tidx_long.to(torch.int32)
        Tk         = tidx_long.numel()

        rw = w[tidx_long, ge]  # [Tk] float32 routing weights

        # Gather hidden states for selected tokens → [Tk, H] contiguous fp8
        hs = hidden_states.index_select(0, tidx_long)

        # GEMM1 + SwiGLU ─────────────────────────────────────────────────────
        C   = torch.empty(Tk, I_dim, device=device, dtype=torch.float32)
        W1  = gemm1_weights[le]         # [4096, 7168]  fp8
        W1sc = gemm1_weights_scale[le]  # [32, 56]      float32

        grid1 = (triton.cdiv(Tk, BLOCK_M), triton.cdiv(I_dim, BLOCK_I))
        _gemm1_swiglu_kernel[grid1](
            hs,  hs.stride(0),  hs.stride(1),
            hidden_states_scale, hidden_states_scale.stride(0), hidden_states_scale.stride(1),
            W1,  W1.stride(0),  W1.stride(1),
            W1sc, W1sc.stride(0), W1sc.stride(1),
            tidx_i32,
            C,   C.stride(0),   C.stride(1),
            Tk, H, I_dim,
            BLOCK_M=BLOCK_M, BLOCK_I=BLOCK_I, BLOCK_K=BLOCK_K,
        )

        # GEMM2 + weighted accumulate ─────────────────────────────────────────
        W2   = gemm2_weights[le]         # [7168, 2048]  fp8
        W2sc = gemm2_weights_scale[le]   # [56, 16]      float32

        grid2 = (triton.cdiv(Tk, BLOCK_M), triton.cdiv(H, BLOCK_H))
        _gemm2_accumulate_kernel[grid2](
            C,   C.stride(0),   C.stride(1),
            W2,  W2.stride(0),  W2.stride(1),
            W2sc, W2sc.stride(0), W2sc.stride(1),
            rw,
            tidx_i32,
            acc, acc.stride(0), acc.stride(1),
            Tk, I_dim, H,
            BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H, BLOCK_K=BLOCK_K,
        )

    # Write final result into DPS output tensor
    output.copy_(acc.to(torch.bfloat16))
