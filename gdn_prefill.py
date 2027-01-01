"""gdn_prefill: picks the token-by-token or the chunkwise kernel from the sequence length and batch size.

Used by part 1 (contiguous bf16 inputs) and by the backbone (fp16 conv output, a / b with a row stride).
"""
import torch
import triton
import triton.language as tl
import gdn_kernels as base
import gdn_chunked as gc

# Smallest T that uses the chunkwise kernels, for B < 4 and B >= 4. None = never.
# autotune.py sets these from timings on the current GPU; the choice depends on nothing but B and T.
CHUNK_MIN_T = {"small": None, "large": None}


@triton.jit
def _prep_strided(QKV, A, Bb, A_LOG, DT_BIAS, RQ, RK, G, BETA, KQ, SA, SB,
                  H: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
    """Per-token scalars; a and b rows are SA / SB elements apart."""
    tok = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    p = QKV + tok * (3 * H * D) + offs_h[:, None] * D + offs_d[None, :]
    q = tl.load(p).to(tl.float32)
    k = tl.load(p + H * D).to(tl.float32)
    rq = (1.0 / tl.sqrt(tl.sum(q * q, axis=1) + 1e-6)) * SCALE
    rk = 1.0 / tl.sqrt(tl.sum(k * k, axis=1) + 1e-6)
    a = tl.load(A + tok * SA + offs_h).to(tl.float32)
    b = tl.load(Bb + tok * SB + offs_h).to(tl.float32)
    x = a + tl.load(DT_BIAS + offs_h)
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    tl.store(RQ + tok * H + offs_h, rq)
    tl.store(RK + tok * H + offs_h, rk)
    tl.store(G + tok * H + offs_h, -tl.exp(tl.load(A_LOG + offs_h)) * sp)
    tl.store(BETA + tok * H + offs_h, tl.sigmoid(b))
    tl.store(KQ + tok * H + offs_h, tl.sum(q * k, axis=1) * rq * rk)


def prep(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,6144] contiguous; a, b [B,T,16], any row stride -> rq, rk, g, beta, kq  [B*T,16] fp32."""
    B, T, _ = qkv.shape
    H, D = 16, 128
    out = [torch.empty((B * T, H), device=qkv.device, dtype=torch.float32) for _ in range(5)]
    _prep_strided[(B * T,)](qkv, a, b, A_log, dt_bias, *out, a.stride(1), b.stride(1), H, D, D ** -0.5,
                            num_warps=4)
    return out


def gdn_prefill_strided(qkv, a, b, A_log, dt_bias):
    B, T, _ = qkv.shape
    H, D = 16, 128
    BV, nw = base.GDN_PREFILL_CFG
    o = torch.empty((B, T, H, D), device=qkv.device, dtype=torch.bfloat16)
    state = torch.empty((B, H, D, D), device=qkv.device, dtype=torch.float32)
    rq, rk, g, beta, kq = prep(qkv, a, b, A_log, dt_bias)
    base._gdn_prefill_kernel[(D // BV, B * H)](qkv, rq, rk, g, beta, kq, o, state, T, H, D, BV,
                                               num_warps=nw)
    return o, state


def gdn_prefill_chunked(qkv, a, b, A_log, dt_bias):
    rq, rk, g, beta, _ = prep(qkv, a, b, A_log, dt_bias)
    return gc.run(qkv, rq, rk, g, beta)


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,6144] contiguous, a / b [B,T,16] -> (o [B,T,16,128] bf16, state [B,16,128,128] fp32)."""
    B, T, _ = qkv.shape
    min_t = CHUNK_MIN_T["large" if B >= 4 else "small"]
    fn = gdn_prefill_strided if min_t is None or T < min_t else gdn_prefill_chunked
    return fn(qkv, a, b, A_log, dt_bias)
