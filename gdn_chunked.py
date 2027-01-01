"""Chunkwise (WY-form) gdn_prefill on tensor cores, split so that no kernel spills registers on sm_89.

Per chunk of L = 64 tokens, gc = running sum of g inside the chunk, S0 = state entering the chunk:
    (I + A) U = beta v ,  (I + A) W = beta e^gc k ,   A_ij = beta_i (k_i.k_j) e^(gc_i - gc_j)   (i > j)
    vn = U - W S0
    o  = (e^gc q) S0 + M vn ,                         M_ij = (q_i.k_j) e^(gc_i - gc_j)          (i >= j)
    S  = e^gc_L S0 + (e^(gc_L - gc) k)^T vn

  _inverse  one program per (sequence-head, chunk): k k^T and q k^T in BK-wide tiles, then (I + A)^-1
  _solve    one program per (sequence-head, chunk): U, W, e^gc q and e^(gc_L - gc) k in BV-wide tiles
  _state    one program per (value tile, sequence-head): walks the chunks with four matrix multiplies each

The chunkwise algorithm is from the Gated DeltaNet paper (arXiv 2412.06464). Splitting the solve into 16-wide sub-blocks
and keeping 32-wide tiles follow flash-linear-attention (MIT license); this implementation is our own.
"""
import torch
import triton
import triton.language as tl

L_CHUNK = 64
SEG_TOKENS = 32768                   # sequence-tokens per segment: bounds the scratch memory (about 660 MB)
STATE_CFG = {"small": (32, 4), "large": (32, 4)}     # (value columns, warps) of _state; large = B >= 4. See autotune.py


@triton.jit
def _inverse(QKV, RQ, RK, G, BETA, XI, M, GC, DL, T, C0, NC,
             H: tl.constexpr, D: tl.constexpr, L: tl.constexpr, BK: tl.constexpr):
    bh = tl.program_id(0)
    c = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    il = tl.arange(0, L)
    jl = tl.arange(0, L)
    tc = (C0 + c) * L + il
    ok = tc < T
    tok = b * T + tc
    sc = tok * H + h
    rq = tl.load(RQ + sc, mask=ok, other=0.0)
    rk = tl.load(RK + sc, mask=ok, other=0.0)
    kk = tl.zeros((L, L), tl.float32)
    qk = tl.zeros((L, L), tl.float32)
    for i in range(0, D // BK):
        p = QKV + tok[:, None] * (3 * H * D) + h * D + (i * BK + tl.arange(0, BK))[None, :]
        k = (tl.load(p + H * D, mask=ok[:, None], other=0.0).to(tl.float32) * rk[:, None]).to(tl.float16)
        q = (tl.load(p, mask=ok[:, None], other=0.0).to(tl.float32) * rq[:, None]).to(tl.float16)
        kt = tl.trans(k)
        kk = tl.dot(k, kt, kk)
        qk = tl.dot(q, kt, qk)
    g = tl.load(G + sc, mask=ok, other=0.0)
    beta = tl.load(BETA + sc, mask=ok, other=0.0)
    low = il[:, None] >= jl[None, :]
    gc = tl.cumsum(g, axis=0)
    gl = tl.sum(g, axis=0)
    decay = tl.where(low, tl.exp(tl.where(low, gc[:, None] - gc[None, :], 0.0)), 0.0)
    slot = (bh * NC + c).to(tl.int64)
    pm = slot * (L * L) + il[:, None] * L + jl[None, :]
    tl.store(M + pm, (qk * decay).to(tl.float16))
    tl.store(GC + slot * L + il, gc)
    tl.store(DL + slot, gl)

    # (I + A)^-1. The four 16 x 16 diagonal blocks are inverted together in fp32 by forward substitution: with strongly
    # correlated keys, power-series inversion cancels badly in fp16. Then block forward substitution on tensor cores.
    A = tl.where(il[:, None] > jl[None, :], beta[:, None] * kk * decay, 0.0)
    same = (il[:, None] // 16) == (jl[None, :] // 16)
    N = tl.where(same, A, 0.0)
    Df = tl.where(il[:, None] == jl[None, :], 1.0, 0.0).to(tl.float32)
    for j in range(0, 15):
        col = tl.sum(tl.where((jl[None, :] % 16) == j, N, 0.0), axis=1)      # column j of each row's own block
        row = tl.sum(tl.where((il[:, None] % 16) == j, Df, 0.0), axis=0)     # row j of each column's own block
        Df = Df - tl.where(same, col[:, None] * row[None, :], 0.0)
    Di = Df.to(tl.float16)
    E = tl.where(same, 0.0, A).to(tl.float16)
    X = Di
    for _ in range(L // 16 - 1):
        X = (Df - tl.dot(Di, tl.dot(E, X).to(tl.float16))).to(tl.float16)
    tl.store(XI + pm, X)


@triton.jit
def _solve(QKV, RQ, RK, BETA, XI, GC, DL, U, W, QD, KD, T, C0, NC,
           H: tl.constexpr, D: tl.constexpr, L: tl.constexpr, BV: tl.constexpr):
    bh = tl.program_id(0)
    c = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    il = tl.arange(0, L)
    tc = (C0 + c) * L + il
    ok = tc < T
    tok = b * T + tc
    sc = tok * H + h
    beta = tl.load(BETA + sc, mask=ok, other=0.0)
    rk = tl.load(RK + sc, mask=ok, other=0.0)
    slot = (bh * NC + c).to(tl.int64)
    gc = tl.load(GC + slot * L + il)
    qscale = tl.load(RQ + sc, mask=ok, other=0.0) * tl.exp(gc)
    kdecay = rk * tl.exp(tl.load(DL + slot) - gc)
    kscale = rk * beta * tl.exp(gc)
    X = tl.load(XI + slot * (L * L) + il[:, None] * L + tl.arange(0, L)[None, :])
    for i in range(0, D // BV):
        dd = i * BV + tl.arange(0, BV)
        p = QKV + tok[:, None] * (3 * H * D) + h * D + dd[None, :]
        po = slot * (L * D) + il[:, None] * D + dd[None, :]
        v = tl.load(p + 2 * H * D, mask=ok[:, None], other=0.0).to(tl.float32) * beta[:, None]
        tl.store(U + po, tl.dot(X, v.to(tl.float16)).to(tl.float16))
        k = tl.load(p + H * D, mask=ok[:, None], other=0.0).to(tl.float32)
        tl.store(KD + po, (k * kdecay[:, None]).to(tl.float16))
        tl.store(W + po, tl.dot(X, (k * kscale[:, None]).to(tl.float16)).to(tl.float16))
        q = tl.load(p, mask=ok[:, None], other=0.0).to(tl.float32)
        tl.store(QD + po, (q * qscale[:, None]).to(tl.float16))


@triton.jit
def _state(U, W, M, QD, KD, DL, O, ST, T, C0, NC,
                 H: tl.constexpr, D: tl.constexpr, L: tl.constexpr, BV: tl.constexpr):
    """Sequential over chunks; one program per (v-tile, batch-head)."""
    pid_v = tl.program_id(0)
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    il = tl.arange(0, L)
    dd = tl.arange(0, D)
    vv = pid_v * BV + tl.arange(0, BV)
    st = ST + (bh.to(tl.int64) * D + dd[:, None]) * D + vv[None, :]
    S = tl.zeros((D, BV), tl.float32)
    if C0 > 0:
        S = tl.load(st)
    for c in range(0, NC):
        slot = (bh * NC + c).to(tl.int64)
        base_ = slot * (L * D)
        po = base_ + il[:, None] * D + dd[None, :]
        S16 = S.to(tl.float16)
        u = tl.load(U + base_ + il[:, None] * D + vv[None, :]).to(tl.float32)
        vn = (u - tl.dot(tl.load(W + po), S16)).to(tl.float16)
        o = tl.dot(tl.load(QD + po), S16) + tl.dot(tl.load(M + slot * (L * L) + il[:, None] * L + tl.arange(0, L)[None, :]), vn)
        tc = (C0 + c) * L + il
        tok = b * T + tc
        tl.store(O + ((tok * H + h) * D)[:, None] + vv[None, :], o.to(O.dtype.element_ty), mask=(tc < T)[:, None])
        kdt = tl.load(KD + base_ + il[None, :] * D + dd[:, None])
        S = S * tl.exp(tl.load(DL + slot)) + tl.dot(kdt, vn)
    tl.store(st, S)


def run(qkv, rq, rk, g, beta):
    """qkv [B,T,6144] contiguous (bf16 or fp16), per-token scalars [B*T,16] fp32 -> (o bf16, state fp32)."""
    B, T, _ = qkv.shape
    H, D, L = 16, 128, L_CHUNK
    BV, nw = STATE_CFG["large" if B >= 4 else "small"]
    dev = qkv.device
    o = torch.empty((B, T, H, D), device=dev, dtype=torch.bfloat16)
    state = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
    nchunk = triton.cdiv(T, L)
    seg = min(nchunk, max(1, SEG_TOKENS // (B * L)))
    n = B * H * seg
    U, W, QD, KD = (torch.empty(n * L * D, device=dev, dtype=torch.float16) for _ in range(4))
    XI, M = (torch.empty(n * L * L, device=dev, dtype=torch.float16) for _ in range(2))
    GC = torch.empty(n * L, device=dev, dtype=torch.float32)
    DL = torch.empty(n, device=dev, dtype=torch.float32)
    for c0 in range(0, nchunk, seg):
        nc = min(seg, nchunk - c0)
        _inverse[(B * H, nc)](qkv, rq, rk, g, beta, XI, M, GC, DL, T, c0, nc, H, D, L, 32, num_warps=4)
        _solve[(B * H, nc)](qkv, rq, rk, beta, XI, GC, DL, U, W, QD, KD, T, c0, nc, H, D, L, 32, num_warps=4)
        _state[(D // BV, B * H)](U, W, M, QD, KD, DL, o, state, T, c0, nc, H, D, L, BV, num_warps=nw)
    return o, state
