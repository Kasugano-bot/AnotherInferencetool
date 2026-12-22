"""Vectorized sm_86 Marlin W4A16 (16x64), W8A16-g128, and FP8-E4M3 quantizers & bit-packers.

Supports pure NumPy everywhere and optional PyTorch (CUDA/CPU) acceleration when available.
All bit layouts match include/ait/pack_format.h and src/kernels/ byte-for-byte.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .format_spec import MARLIN_TILE_K, MARLIN_TILE_N

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Precomputed sm_86 Marlin 16x64 tile bit-packing index tables
#
# For one 16x64 tile:
#   4 words (w = 0..3) x 32 warp lanes (lane = 0..31, g = lane // 4, t = lane % 4)
#   Each uint32 word holds 8 nibbles [0..7]:
#     nib 0 (bits  0.. 3): (k = 2*t,     n = 16*w + g)
#     nib 1 (bits  4.. 7): (k = 2*t + 8, n = 16*w + g)
#     nib 2 (bits  8..11): (k = 2*t,     n = 16*w + g + 8)
#     nib 3 (bits 12..15): (k = 2*t + 8, n = 16*w + g + 8)
#     nib 4 (bits 16..19): (k = 2*t + 1, n = 16*w + g)
#     nib 5 (bits 20..23): (k = 2*t + 9, n = 16*w + g)
#     nib 6 (bits 24..27): (k = 2*t + 1, n = 16*w + g + 8)
#     nib 7 (bits 28..31): (k = 2*t + 9, n = 16*w + g + 8)
# ---------------------------------------------------------------------------


def _build_marlin_tile_indices() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return lane-major [32, 4, 8] (k_idx, n_idx) + 64-col scale_perm & scale_unperm.

    Matches include/ait/pack_format.h and @kernels (#14) EXACTLY:
      - Tile word offset: tn*128 + lane*4 + j  (lane in 0..31, col=lane//4, t=lane%4, j in 0..3)
        enabling coalesced 128-bit ld.global.v4.u32 per thread.
      - Scales permuted within each 64-col block by scale_perm[8*c + m] = c + 8*m (c,m in 0..7)
        so lane i (col=i//4) loads 8 contiguous scales at tn*64 + 8*col in 1x 128-bit load.
    """
    k_idx = np.zeros((32, 4, 8), dtype=np.int32)
    n_idx = np.zeros((32, 4, 8), dtype=np.int32)
    for lane in range(32):
        col = lane // 4
        t = lane % 4
        for j in range(4):
            c0 = 16 * j + col
            c1 = c0 + 8
            k_idx[lane, j] = [
                2 * t,
                2 * t + 8,
                2 * t,
                2 * t + 8,
                2 * t + 1,
                2 * t + 9,
                2 * t + 1,
                2 * t + 9,
            ]
            n_idx[lane, j] = [c0, c0, c1, c1, c0, c0, c1, c1]

    scale_perm = np.zeros(64, dtype=np.int32)
    for c in range(8):
        for m in range(8):
            scale_perm[8 * c + m] = c + 8 * m
    scale_unperm = np.argsort(scale_perm).astype(np.int32)
    return k_idx, n_idx, scale_perm, scale_unperm


_MARLIN_K_IDX, _MARLIN_N_IDX, _MARLIN_SCALE_PERM, _MARLIN_SCALE_UNPERM = _build_marlin_tile_indices()
_MARLIN_FLAT_IDX = (_MARLIN_K_IDX * MARLIN_TILE_N + _MARLIN_N_IDX).reshape(-1)  # [1024]
# Verify bijection: every one of the 16*64=1024 elements appears exactly once.
assert np.array_equal(np.sort(_MARLIN_FLAT_IDX), np.arange(1024, dtype=np.int32))
assert np.array_equal(np.sort(_MARLIN_SCALE_PERM), np.arange(64, dtype=np.int32))


def permute_marlin_scales(scales_kn: np.ndarray) -> np.ndarray:
    """Apply 64-col Marlin scale permutation scale_perm[8*c + m] = c + 8*m to [K/g, N] FP16."""
    ng, n = scales_kn.shape
    if n % 64 != 0:
        raise ValueError(f"Marlin scales require N%64==0, got {n}")
    s_tiles = scales_kn.reshape(ng, n // 64, 64)
    return np.ascontiguousarray(s_tiles[:, :, _MARLIN_SCALE_PERM].reshape(ng, n))


def unpermute_marlin_scales(scales_perm: np.ndarray) -> np.ndarray:
    """Inverse of permute_marlin_scales."""
    ng, n = scales_perm.shape
    s_tiles = scales_perm.reshape(ng, n // 64, 64)
    return np.ascontiguousarray(s_tiles[:, :, _MARLIN_SCALE_UNPERM].reshape(ng, n))


def pack_marlin_w4(q_int4: np.ndarray) -> np.ndarray:
    """Pack unsigned INT4 matrix q_int4[K, N] (values 0..15) into sm_86 Marlin uint32[K/16, N*2].

    Logical tile layout: [K/16, N/64, 32, 4] (word offset tn*128 + lane*4 + j).
    """
    if q_int4.ndim != 2:
        raise ValueError(f"Expected 2D [K, N] array, got shape {q_int4.shape}")
    k, n = q_int4.shape
    if k % MARLIN_TILE_K != 0 or n % MARLIN_TILE_N != 0:
        raise ValueError(f"Marlin tile requires K%16==0 and N%64==0, got ({k}, {n})")

    # [K/16, 16, N/64, 64] -> [K/16, N/64, 1024]
    tiles = (
        q_int4.astype(np.uint32, copy=False)
        .reshape(k // MARLIN_TILE_K, MARLIN_TILE_K, n // MARLIN_TILE_N, MARLIN_TILE_N)
        .transpose(0, 2, 1, 3)
        .reshape(k // MARLIN_TILE_K, n // MARLIN_TILE_N, 1024)
    )
    # Gather into [K/16, N/64, 32, 4, 8]
    permuted = tiles[:, :, _MARLIN_FLAT_IDX].reshape(
        k // MARLIN_TILE_K, n // MARLIN_TILE_N, 32, 4, 8
    )
    shifts = np.arange(8, dtype=np.uint32) * 4
    packed = np.bitwise_or.reduce((permuted & np.uint32(0xF)) << shifts, axis=-1)
    # Flatten [N/64, 32, 4] -> [N*2]
    return np.ascontiguousarray(packed.reshape(k // MARLIN_TILE_K, n * 2), dtype=np.uint32)


def unpack_marlin_w4(packed: np.ndarray, k: int, n: int) -> np.ndarray:
    """Inverse of pack_marlin_w4: returns unsigned uint8[K, N] in [0..15]."""
    if packed.shape != (k // MARLIN_TILE_K, n * 2):
        raise ValueError(f"Unexpected packed shape {packed.shape} for ({k}, {n})")
    words = packed.reshape(k // MARLIN_TILE_K, n // MARLIN_TILE_N, 32, 4, 1)
    shifts = np.arange(8, dtype=np.uint32) * 4
    nibbles = ((words >> shifts) & np.uint32(0xF)).astype(np.uint8)
    tiles = np.empty((k // MARLIN_TILE_K, n // MARLIN_TILE_N, 1024), dtype=np.uint8)
    tiles[:, :, _MARLIN_FLAT_IDX] = nibbles.reshape(k // MARLIN_TILE_K, n // MARLIN_TILE_N, 1024)
    return (
        tiles.reshape(k // MARLIN_TILE_K, n // MARLIN_TILE_N, MARLIN_TILE_K, MARLIN_TILE_N)
        .transpose(0, 2, 1, 3)
        .reshape(k, n)
    )


def quantize_w4a16_marlin(
    weight_out_in: np.ndarray,
    group_size: int = 128,
    awq_input_scale: Optional[np.ndarray] = None,
    mse_clip_grid: int = 12,
    use_torch_cuda: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize HF linear weight [N_out, K_in] (FP32) -> (marlin_qweight[K/16, N*2], scales[K/g, N] FP16).

    Applies optional AWQ input-channel scaling and MSE-optimal symmetric groupwise clipping
    (unsigned 0..15 with zero-point = 8, symmetric range [-7, +7] to keep unbiased zero-point).
    """
    if weight_out_in.ndim != 2:
        raise ValueError(f"Expected 2D [N, K] weight, got {weight_out_in.shape}")
    n, k = weight_out_in.shape
    if k % group_size != 0:
        raise ValueError(f"K={k} not divisible by group_size={group_size}")
    if k % MARLIN_TILE_K != 0 or n % MARLIN_TILE_N != 0:
        raise ValueError(f"Marlin requires K%16==0, N%64==0; got N={n}, K={k}")

    # Transpose to W[K, N]
    w_kn = np.ascontiguousarray(weight_out_in.T, dtype=np.float32)
    imp_k: Optional[np.ndarray] = None
    if awq_input_scale is not None:
        s_k = awq_input_scale.reshape(k, 1).astype(np.float32)
        w_kn = w_kn * s_k
        # Under AWQ s_k = x_rms^alpha, residual error in output space is weighted by (x_rms/s_k)^2 ~ s_k^2.
        imp_k = (s_k * s_k).reshape(k)

    if use_torch_cuda and _HAS_TORCH and torch.cuda.is_available():
        q_int4, scales_f16 = _quantize_w4_torch(w_kn, group_size, mse_clip_grid, imp_k)
    else:
        q_int4, scales_f16 = _quantize_w4_numpy(w_kn, group_size, mse_clip_grid, imp_k)

    packed = pack_marlin_w4(q_int4)
    scales_perm = permute_marlin_scales(scales_f16)
    return packed, scales_perm


def _quantize_w4_numpy(
    w_kn: np.ndarray,
    group_size: int,
    mse_clip_grid: int,
    imp_k: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    k, n = w_kn.shape
    ng = k // group_size
    wg = w_kn.reshape(ng, group_size, n)  # [ng, g, N]
    imp = imp_k.reshape(ng, group_size, 1) if imp_k is not None else None
    max_abs = np.max(np.abs(wg), axis=1)  # [ng, N]
    max_abs = np.maximum(max_abs, 1e-8)

    # Full 16-level symmetric-zp=8 INT4 in [-8, +7] -> unsigned [0..15] (exact 0 -> 8).
    # Optimal Gaussian clip threshold for group_size=128 is ~0.62-0.75 of max_abs.
    best_scale = max_abs / 7.5
    if mse_clip_grid > 1:
        best_err = np.full((ng, n), np.inf, dtype=np.float32)
        for step in range(mse_clip_grid):
            ratio = 1.0 - 0.45 * (step / max(1, mse_clip_grid - 1))
            cand_scale = np.maximum((max_abs * ratio) / 7.5, 1e-7)
            q = np.clip(np.round(wg / cand_scale[:, None, :]), -8.0, 7.0)
            # Closed-form (importance-weighted) L2-optimal scale polish: s* = <imp*w, q> / <imp*q, q>
            if imp is not None:
                denom = np.maximum(np.sum(imp * q * q, axis=1), 1e-8)
                opt_scale = np.maximum(np.sum(imp * wg * q, axis=1) / denom, 1e-7)
            else:
                denom = np.maximum(np.sum(q * q, axis=1), 1e-8)
                opt_scale = np.maximum(np.sum(wg * q, axis=1) / denom, 1e-7)
            opt_scale_f16 = np.maximum(opt_scale.astype(np.float16).astype(np.float32), 1e-7)
            q2 = np.clip(np.round(wg / opt_scale_f16[:, None, :]), -8.0, 7.0)
            diff2 = (wg - q2 * opt_scale_f16[:, None, :]) ** 2
            err = np.mean(imp * diff2, axis=1) if imp is not None else np.mean(diff2, axis=1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_scale = np.where(better, opt_scale_f16, best_scale)

    scales_f16 = np.maximum(best_scale.astype(np.float16), np.float16(1e-6))
    scales_f32 = scales_f16.astype(np.float32)
    q_signed = np.clip(np.round(wg / scales_f32[:, None, :]), -8.0, 7.0).astype(np.int32)
    q_u8 = (q_signed + 8).astype(np.uint8).reshape(k, n)
    return q_u8, np.ascontiguousarray(scales_f16)


def _quantize_w4_torch(
    w_kn: np.ndarray,
    group_size: int,
    mse_clip_grid: int,
    imp_k: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    k, n = w_kn.shape
    ng = k // group_size
    device = torch.device("cuda")
    wg = torch.from_numpy(w_kn).to(device=device, dtype=torch.float32).reshape(ng, group_size, n)
    imp = (
        torch.from_numpy(imp_k).to(device=device, dtype=torch.float32).reshape(ng, group_size, 1)
        if imp_k is not None
        else None
    )
    max_abs = wg.abs().amax(dim=1).clamp_min(1e-8)
    best_scale = max_abs / 7.5
    if mse_clip_grid > 1:
        best_err = torch.full((ng, n), float("inf"), device=device, dtype=torch.float32)
        for step in range(mse_clip_grid):
            ratio = 1.0 - 0.45 * (step / max(1, mse_clip_grid - 1))
            cand = ((max_abs * ratio) / 7.5).clamp_min(1e-7)
            q = torch.round(wg / cand.unsqueeze(1)).clamp(-8.0, 7.0)
            if imp is not None:
                denom = (imp * q * q).sum(dim=1).clamp_min(1e-8)
                opt_scale = ((imp * wg * q).sum(dim=1) / denom).clamp_min(1e-7)
            else:
                denom = (q * q).sum(dim=1).clamp_min(1e-8)
                opt_scale = ((wg * q).sum(dim=1) / denom).clamp_min(1e-7)
            opt_f16 = opt_scale.to(torch.float16).to(torch.float32).clamp_min(1e-7)
            q2 = torch.round(wg / opt_f16.unsqueeze(1)).clamp(-8.0, 7.0)
            diff2 = (wg - q2 * opt_f16.unsqueeze(1)).pow(2)
            err = (imp * diff2).mean(dim=1) if imp is not None else diff2.mean(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, opt_f16, best_scale)

    scales_f16 = best_scale.to(torch.float16).clamp_min(1e-6)
    scales_f32 = scales_f16.to(torch.float32)
    q_u8 = (
        torch.round(wg / scales_f32.unsqueeze(1)).clamp(-8.0, 7.0).to(torch.int32) + 8
    ).to(torch.uint8).reshape(k, n)
    return q_u8.cpu().numpy(), np.ascontiguousarray(scales_f16.cpu().numpy())


def dequantize_w4a16_marlin(packed: np.ndarray, scales_perm_f16: np.ndarray, group_size: int) -> np.ndarray:
    """Dequantize Marlin packed W4A16 (with Marlin-permuted scales) back to HF layout [N_out, K_in] FP32."""
    ng, n = scales_perm_f16.shape
    k = ng * group_size
    q_u8 = unpack_marlin_w4(packed, k, n)
    q_signed = q_u8.astype(np.float32) - 8.0
    scales_f32 = unpermute_marlin_scales(scales_perm_f16).astype(np.float32)
    w_kn = (q_signed.reshape(ng, group_size, n) * scales_f32[:, None, :]).reshape(k, n)
    return np.ascontiguousarray(w_kn.T, dtype=np.float32)


# ---------------------------------------------------------------------------
# W8A16 Group-128 Quantizer (--profile fidelity)
# Layout: qweight INT8[N_out, K_in] (symmetric [-127..127]), scales FP16[N_out, K_in / group_size]
# ---------------------------------------------------------------------------


def quantize_w8a16_groupwise(
    weight_out_in: np.ndarray, group_size: int = 128
) -> Tuple[np.ndarray, np.ndarray]:
    if weight_out_in.ndim != 2:
        raise ValueError(f"Expected 2D [N, K] weight, got {weight_out_in.shape}")
    n, k = weight_out_in.shape
    if k % group_size != 0:
        raise ValueError(f"K={k} not divisible by group_size={group_size}")
    ng = k // group_size
    wg = weight_out_in.astype(np.float32, copy=False).reshape(n, ng, group_size)
    max_abs = np.maximum(np.max(np.abs(wg), axis=-1), 1e-8)
    scales_f16 = np.maximum((max_abs / 127.0).astype(np.float16), np.float16(1e-7))
    scales_f32 = scales_f16.astype(np.float32)
    q_i8 = np.clip(np.round(wg / scales_f32[:, :, None]), -127.0, 127.0).astype(np.int8).reshape(n, k)
    return np.ascontiguousarray(q_i8), np.ascontiguousarray(scales_f16)


def dequantize_w8a16_groupwise(q_i8: np.ndarray, scales_f16: np.ndarray, group_size: int) -> np.ndarray:
    n, k = q_i8.shape
    ng = k // group_size
    w = q_i8.astype(np.float32).reshape(n, ng, group_size) * scales_f16.astype(np.float32)[:, :, None]
    return np.ascontiguousarray(w.reshape(n, k), dtype=np.float32)


# ---------------------------------------------------------------------------
# Software IEEE FP8-E4M3FN encoder/decoder (bias=7, max finite=448.0, no inf)
# Matches CUDA __nv_fp8_e4m3 exactly for Tier-1 RAM Layer-1 PLE/Engram table!
# ---------------------------------------------------------------------------

_FP8_E4M3_MAX = 448.0


def _build_fp8_e4m3_lut() -> np.ndarray:
    """256-entry exact FP32 decode LUT for uint8 FP8-E4M3FN."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0xF and mant == 0x7:
            lut[code] = np.nan
        elif exp == 0:
            lut[code] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[code] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_FP8_E4M3_LUT = _build_fp8_e4m3_lut()


def fp32_to_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Vectorized float32 -> uint8 FP8-E4M3FN (round-to-nearest-even, saturate to +-448)."""
    xf = np.clip(np.ascontiguousarray(x, dtype=np.float32), -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    u32 = xf.view(np.uint32)
    sign = ((u32 >> 31) & np.uint32(1)) << 7
    abs_u32 = u32 & np.uint32(0x7FFFFFFF)
    exp32 = (abs_u32 >> 23).astype(np.int32) - 127
    mant32 = abs_u32 & np.uint32(0x7FFFFF)

    out = np.zeros(xf.shape, dtype=np.uint8)

    # Normal E4M3 range: unbiased exp in [-6, 8] -> biased exp8 in [1, 15]
    normal_mask = exp32 >= -6
    if np.any(normal_mask):
        e8 = (exp32[normal_mask] + 7).astype(np.uint32)
        m23 = mant32[normal_mask]
        # Round mantissa from 23 bits to 3 bits (round-to-nearest-even)
        m_top = m23 >> 20
        rem = m23 & np.uint32(0xFFFFF)
        half = np.uint32(0x80000)
        round_up = (rem > half) | ((rem == half) & ((m_top & 1) == 1))
        m3 = m_top + round_up.astype(np.uint32)
        carry = m3 >= 8
        e8 = e8 + carry.astype(np.uint32)
        m3 = np.where(carry, np.uint32(0), m3)
        # Clamp max finite (exp=15, mant=6 => 448.0; avoid 15,7 which is NaN)
        overflow = (e8 > 15) | ((e8 == 15) & (m3 >= 7))
        e8 = np.where(overflow, np.uint32(15), e8)
        m3 = np.where(overflow, np.uint32(6), m3)
        out[normal_mask] = (sign[normal_mask] | (e8 << 3) | m3).astype(np.uint8)

    # Subnormal E4M3 range: unbiased exp in [-10, -7]
    sub_mask = (~normal_mask) & (abs_u32 > 0)
    if np.any(sub_mask):
        # Value is |x| / 2^-9 rounded to nearest integer in [0..8]
        scaled = np.abs(xf[sub_mask]) * 512.0
        q = np.rint(scaled).astype(np.uint32)
        # q == 8 promotes to smallest normal (exp=1, mant=0)
        code = np.where(q >= 8, np.uint32(0x08), q)
        out[sub_mask] = (sign[sub_mask] | code).astype(np.uint8)

    return out


def fp8_e4m3_to_fp32(codes: np.ndarray) -> np.ndarray:
    """Exact uint8 FP8-E4M3FN -> float32 decode."""
    return _FP8_E4M3_LUT[codes]


def quantize_engram_rows_fp8(
    rows_fp32: np.ndarray, use_torch_cuda: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row FP8-E4M3 quantization for Layer-1 PLE/Engram table [R, 128].

    Returns (fp8_codes uint8[R, 128], row_scales fp16[R]).
    Uses native PyTorch float8_e4m3fn on CUDA when use_torch_cuda=True, else exact NumPy IEEE E4M3FN.
    """
    if use_torch_cuda and _HAS_TORCH and torch.cuda.is_available() and hasattr(torch, "float8_e4m3fn"):
        t = torch.from_numpy(np.ascontiguousarray(rows_fp32, dtype=np.float32)).cuda()
        max_abs = t.abs().amax(dim=1).clamp_min(1e-8)
        scales_f16 = (max_abs / _FP8_E4M3_MAX).to(torch.float16).clamp_min(1e-7)
        scaled = (t / scales_f16.to(torch.float32).unsqueeze(1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        fp8_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
        return np.ascontiguousarray(fp8_u8.cpu().numpy()), np.ascontiguousarray(scales_f16.cpu().numpy())

    max_abs = np.maximum(np.max(np.abs(rows_fp32), axis=1), 1e-8)
    scales_f16 = np.maximum((max_abs / _FP8_E4M3_MAX).astype(np.float16), np.float16(1e-7))
    scales_f32 = scales_f16.astype(np.float32)
    fp8 = fp32_to_fp8_e4m3(rows_fp32 / scales_f32[:, None])
    return np.ascontiguousarray(fp8), np.ascontiguousarray(scales_f16)


def dequantize_engram_rows_fp8(fp8: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    return fp8_e4m3_to_fp32(fp8) * scales_f16.astype(np.float32)[:, None]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


def snr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    rf = ref.astype(np.float64).ravel()
    err = rf - approx.astype(np.float64).ravel()
    sig_p = float(np.mean(rf * rf))
    err_p = float(np.mean(err * err))
    if err_p <= 1e-30:
        return 120.0
    return float(10.0 * np.log10(sig_p / err_p))
