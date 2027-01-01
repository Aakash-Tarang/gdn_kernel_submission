"""Part 2: int8 weight-only projections for decode.

At decode sizes a projection reads its whole weight matrix once per step, so its cost is the bytes it reads. Weights are
stored as int8 with one fp32 scale per output row (activations are not quantized). The layout is blocked,
[N/32, K, 32]: each program streams one contiguous piece of memory.
"""
import torch
import triton
import triton.language as tl

BN = 32
MAX_ROWS = 64                        # larger inputs (prefill) use the fp16 weights
GEMV_CFG = (64, 4)                   # (K tile, warps) for one row; may be replaced by autotune.py
KINDS = ("head", "gu", "down", "wp", "out", "wqkv", "o")


@triton.jit
def _gemv(X, W, SC, OUT, K, BK: tl.constexpr, BN: tl.constexpr):
    """y[n] = SC[n] * sum_k W[n, k] X[k]. One partial sum per lane, a single reduction at the end."""
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    wb = W + pid.to(tl.int64) * K * BN
    acc = tl.zeros((BK, BN), tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        w = tl.load(wb + kk[:, None] * BN + tl.arange(0, BN)[None, :]).to(tl.float32)
        x = tl.load(X + kk).to(tl.float32)
        acc += w * x[:, None]
    y = tl.sum(acc, axis=0) * tl.load(SC + offs_n)
    tl.store(OUT + offs_n, y.to(OUT.dtype.element_ty))


@triton.jit
def _gemm(X, W, SC, OUT, M, N, K, BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    """Y = (X W^T) * SC for a small number of rows M <= BM, on fp16 tensor cores."""
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    m_ok = offs_m < M
    offs_n = pid * BN + tl.arange(0, BN)
    wb = W + pid.to(tl.int64) * K * BN
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        w = tl.load(wb + kk[:, None] * BN + tl.arange(0, BN)[None, :]).to(tl.float16)
        x = tl.load(X + offs_m[:, None] * K + kk[None, :], mask=m_ok[:, None], other=0.0).to(tl.float16)
        acc = tl.dot(x, w, acc)
    y = acc * tl.load(SC + offs_n)[None, :]
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], y.to(OUT.dtype.element_ty), mask=m_ok[:, None])


def supported(w):
    return w.shape[0] % BN == 0 and w.shape[1] % 64 == 0


def quantize(w):
    """[N, K] float -> (int8 [N/32, K, 32], fp32 scale [N]); symmetric, per output row."""
    N, K = w.shape
    w = w.float()
    s = w.abs().amax(dim=1, keepdim=True).clamp_(min=1e-8) / 127.0
    q = torch.round(w / s).clamp_(-127, 127).to(torch.int8)
    return q.view(N // BN, BN, K).transpose(1, 2).contiguous(), s.squeeze(1).contiguous()


def linear(x, q, s, gemv_cfg=None):
    """x [M, K] contiguous fp16, 1 <= M <= 64."""
    M, K = x.shape
    N = s.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 1:
        BK, nw = gemv_cfg or GEMV_CFG
        _gemv[(N // BN,)](x, q, s, out, K, BK, BN, num_warps=nw)
    else:
        BM = 16 if M <= 16 else (32 if M <= 32 else 64)
        _gemm[(N // BN,)](x, q, s, out, M, N, K, BM, 64, BN, num_warps=4)
    return out


class Int8Mixin:
    """Adds int8 copies of the weights for which autotune.py found the int8 kernel faster on this GPU."""
    INT8_SCOPE = KINDS

    def __init__(self, weights, dims, *a, **kw):
        super().__init__(weights, dims, *a, **kw)
        import autotune
        self.q8 = {}
        self.q8_use = autotune.tune_int8(self) if self.dev.type == "cuda" else {}   # kind -> (one row, many rows)
        for key, w in self.weight_items():
            if any(self.q8_use.get(key.split(".")[-1], ())):
                self.q8[key] = quantize(w)

    def weight_items(self):
        yield "head", self.embed
        for i, L in enumerate(self.layers):
            for nm in KINDS[1:]:
                if nm in L:
                    yield f"{i}.{nm}", L[nm]

    def _lin(self, x, w, key):
        M = x.shape[0]
        use = self.q8_use.get(key.split(".")[-1]) if M <= MAX_ROWS else None
        if use is None or not use[M > 1]:
            return super()._lin(x, w, key)
        return linear(x.to(self.cdt).contiguous(), *self.q8[key])
