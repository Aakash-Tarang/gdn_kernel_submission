"""Part 2: full attention of one new token over the KV cache.

A decode step has g = 4 query rows per KV head and up to thousands of cached positions, so its cost is reading the cache.
PyTorch's kernels parallelize over queries, which leaves one or two programs streaming the whole cache of a sequence. Here
the cache is split by position instead:

  _attn_part      one program per (block of 256 positions, sequence and KV head): K and V are read once, with a running
                  (online) softmax, giving a partial maximum, sum of weights and weighted sum of V per query
  _attn_combine   one program per (sequence and KV head, query): merges the partial results exactly
"""
import torch
import triton
import triton.language as tl

PB = 256                             # cached positions per program
ATTN_CFG = {"small": None, "large": None}    # None: PyTorch SDPA; else (positions per tile, warps). large = B >= 8.
#                                              autotune.py sets these from timings on the current GPU


@triton.jit
def _attn_part(Q, KC, VC, POS, ACC, MX, SM, LMAX, NS, scale,
               G: tl.constexpr, QM: tl.constexpr, HD: tl.constexpr, PB: tl.constexpr, BK: tl.constexpr):
    s = tl.program_id(0)
    bk = tl.program_id(1).to(tl.int64)
    gi = tl.arange(0, QM)                                           # query rows, padded from G to the 16 tl.dot needs
    gm = gi < G
    dd = tl.arange(0, HD)
    last = tl.load(POS)
    q = tl.load(Q + (bk * G + gi)[:, None] * HD + dd[None, :], mask=gm[:, None], other=0.0).to(tl.float16)
    m = tl.full((QM,), -1.0e30, tl.float32)
    n = tl.zeros((QM,), tl.float32)
    acc = tl.zeros((QM, HD), tl.float32)
    for p0 in range(0, PB, BK):
        pp = s * PB + p0 + tl.arange(0, BK)
        ok = (pp < LMAX) & (pp <= last)
        off = (bk * LMAX + pp)[:, None] * HD + dd[None, :]
        k = tl.load(KC + off, mask=ok[:, None], other=0.0)
        sc = tl.where(ok[None, :], tl.dot(q, tl.trans(k)) * scale, -1.0e30)
        m1 = tl.maximum(m, tl.max(sc, axis=1))
        w = tl.where(ok[None, :], tl.exp(sc - m1[:, None]), 0.0)
        r = tl.exp(m - m1)
        n = n * r + tl.sum(w, axis=1)
        v = tl.load(VC + off, mask=ok[:, None], other=0.0)
        acc = acc * r[:, None] + tl.dot(w.to(tl.float16), v)
        m = m1
    slot = (bk * NS + s) * G + gi
    tl.store(MX + slot, m, mask=gm)
    tl.store(SM + slot, n, mask=gm)
    tl.store(ACC + slot[:, None] * HD + dd[None, :], acc, mask=gm[:, None])


@triton.jit
def _attn_combine(ACC, MX, SM, OUT, NS, G: tl.constexpr, HD: tl.constexpr, NP: tl.constexpr):
    g = tl.program_id(0)
    bk = tl.program_id(1).to(tl.int64)
    ss = tl.arange(0, NP)
    ok = ss < NS
    dd = tl.arange(0, HD)
    slot = (bk * NS + ss) * G + g
    m = tl.load(MX + slot, mask=ok, other=-1.0e30)
    w = tl.exp(m - tl.max(m, axis=0))
    n = tl.sum(w * tl.load(SM + slot, mask=ok, other=0.0), axis=0)
    a = tl.load(ACC + slot[:, None] * HD + dd[None, :], mask=ok[:, None], other=0.0)
    y = tl.sum(a * w[:, None], axis=0) / n
    tl.store(OUT + (bk * G + g) * HD + dd, y.to(OUT.dtype.element_ty))


def attend(q, kc, vc, pos, scale, cfg):
    """q [B, KV, g, hd], kc / vc [B, KV, L, hd] fp16 contiguous, pos [1] int64: attends to positions 0..pos."""
    B, KV, g, hd = q.shape
    L = kc.shape[2]
    BK, nw = cfg
    NS = triton.cdiv(L, PB)
    n = B * KV * NS * g
    acc = torch.empty(n * hd, device=q.device, dtype=torch.float32)
    mx, sm = (torch.empty(n, device=q.device, dtype=torch.float32) for _ in range(2))
    out = torch.empty_like(q)
    _attn_part[(NS, B * KV)](q, kc, vc, pos, acc, mx, sm, L, NS, scale, g, 16, hd, PB, BK, num_warps=nw)
    _attn_combine[(g, B * KV)](acc, mx, sm, out, NS, g, hd, triton.next_power_of_2(NS), num_warps=4)
    return out


class AttentionMixin:
    def __init__(self, weights, dims, *a, **kw):
        super().__init__(weights, dims, *a, **kw)
        import autotune
        if self.dev.type == "cuda" and self.cdt == torch.float16:
            autotune.tune_attention(self)

    def _attend_cache(self, q, kc, vc, mask, scale):
        B, KV, g, hd = q.shape
        cfg = ATTN_CFG["large" if B >= 8 else "small"]
        if cfg is None or hd % 16 or hd & (hd - 1) or g > 16:
            return super()._attend_cache(q, kc, vc, mask, scale)
        return attend(q.contiguous(), kc, vc, self.pos, scale, cfg)
