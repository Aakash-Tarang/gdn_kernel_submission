"""Part 1: conv1d_prefill, conv1d_decode, gdn_decode, gated_rmsnorm and the token-by-token gdn_prefill (Triton).

Offsets in the qkv row: q at 0, k at H*D, v at 2*H*D. The chunkwise gdn_prefill is in gdn_chunked.py.
"""
import torch
import triton
import triton.language as tl

H_FIXED = 16
D_FIXED = 128

# ---------------------------------------------------------------- launch configurations
# Defaults. autotune.py may replace them once, at import, by the fastest measured configuration on the current GPU.
CONV_PREFILL_CFG = (64, 64, 8)       # (time steps, channels, warps) per program
CONV_DECODE_CFG = (128, 4)           # (channels, warps) per program
GDN_PREFILL_CFG = (16, 1)            # (value columns, warps) of the token-by-token prefill kernel
GDN_DECODE_CFG = {"small": (32, 1), "large": (8, 4)}   # (value columns, warps); large = B >= 16
RMS_CFG = (8, 8)                     # (rows, warps) per program


@triton.jit
def _softplus(x):
    return tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))


# =====================================================================================================
# 1. conv1d_prefill
# =====================================================================================================
@triton.jit
def _conv1d_prefill_tile_kernel(X, W, Y, S, T, C, NT, BT: tl.constexpr, BC: tl.constexpr,
                                EVEN_C: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)

    tc = pid_t * BT + tl.arange(0, BT)
    cc = pid_c * BC + tl.arange(0, BC)
    m_t = tc < T
    jr = tl.arange(0, 4)
    m_c = cc < C if not EVEN_C else cc >= 0

    if EVEN_C:
        w4 = tl.load(W + cc[:, None] * 4 + jr[None, :]).to(tl.float32)
    else:
        w4 = tl.load(W + cc[:, None] * 4 + jr[None, :], mask=m_c[:, None], other=0.0).to(tl.float32)

    xb = X + b * T * C
    acc = tl.zeros((BT, BC), tl.float32)
    for j in tl.static_range(4):
        st = tc - 3 + j
        mrow = m_t & (st >= 0)
        if EVEN_C:
            xv = tl.load(xb + st[:, None] * C + cc[None, :], mask=mrow[:, None], other=0.0)
        else:
            xv = tl.load(xb + st[:, None] * C + cc[None, :],
                         mask=mrow[:, None] & m_c[None, :], other=0.0)
        xv = xv.to(tl.float32)
        wj = tl.sum(tl.where(jr[None, :] == j, w4, 0.0), axis=1)
        acc += xv * wj[None, :]

    y = acc * tl.sigmoid(acc)
    if EVEN_C:
        tl.store(Y + b * T * C + tc[:, None] * C + cc[None, :], y, mask=m_t[:, None])
    else:
        tl.store(Y + b * T * C + tc[:, None] * C + cc[None, :], y,
                 mask=m_t[:, None] & m_c[None, :])

    if pid_t == NT - 1:
        jt = T - 4 + jr
        if EVEN_C:
            sv = tl.load(xb + jt[:, None] * C + cc[None, :], mask=(jt >= 0)[:, None], other=0.0)
            tl.store(S + b * C * 4 + cc[None, :] * 4 + jr[:, None], sv)
        else:
            sv = tl.load(xb + jt[:, None] * C + cc[None, :],
                         mask=(jt >= 0)[:, None] & m_c[None, :], other=0.0)
            tl.store(S + b * C * 4 + cc[None, :] * 4 + jr[:, None], sv, mask=m_c[None, :])


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    B, T, C = x.shape
    y = torch.empty_like(x)
    conv_state = torch.empty((B, C, 4), device=x.device, dtype=x.dtype)
    BT, BC, nw = CONV_PREFILL_CFG
    NT = triton.cdiv(T, BT)
    _conv1d_prefill_tile_kernel[(triton.cdiv(C, BC), NT, B)](
        x, weight, y, conv_state, T, C, NT, BT=BT, BC=BC,
        EVEN_C=(C % BC == 0), num_warps=nw, num_stages=2)
    return y, conv_state


# =====================================================================================================
# 2. conv1d_decode
# =====================================================================================================
@triton.jit
def _conv1d_decode_kernel(X, ST, W, Y, C, BC: tl.constexpr, EVEN_C: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    cc = pid * BC + tl.arange(0, BC)
    jr = tl.arange(0, 4)
    f = jr[None, :]
    m = cc < C if not EVEN_C else cc >= 0

    sp = ST + b * C * 4 + cc[:, None] * 4 + jr[None, :]
    if EVEN_C:
        s = tl.load(sp).to(tl.float32)
        xv = tl.load(X + b * C + cc).to(tl.float32)
        w4 = tl.load(W + cc[:, None] * 4 + jr[None, :]).to(tl.float32)
    else:
        s = tl.load(sp, mask=m[:, None], other=0.0).to(tl.float32)
        xv = tl.load(X + b * C + cc, mask=m, other=0.0).to(tl.float32)
        w4 = tl.load(W + cc[:, None] * 4 + jr[None, :], mask=m[:, None], other=0.0).to(tl.float32)

    s1 = tl.sum(tl.where(f == 1, s, 0.0), 1)
    s2 = tl.sum(tl.where(f == 2, s, 0.0), 1)
    s3 = tl.sum(tl.where(f == 3, s, 0.0), 1)
    ns = tl.where(f == 0, s1[:, None],
         tl.where(f == 1, s2[:, None],
         tl.where(f == 2, s3[:, None], xv[:, None])))

    acc = tl.sum(w4 * ns, 1)
    y = acc * tl.sigmoid(acc)

    if EVEN_C:
        tl.store(sp, ns)
        tl.store(Y + b * C + cc, y)
    else:
        tl.store(sp, ns, mask=m[:, None])
        tl.store(Y + b * C + cc, y, mask=m)


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (in place), weight [C,K] bf16 -> y [B,C] bf16."""
    B, C = x.shape
    y = torch.empty_like(x)
    BC, nw = CONV_DECODE_CFG
    _conv1d_decode_kernel[(triton.cdiv(C, BC), B)](
        x, conv_state, weight, y, C, BC=BC, EVEN_C=(C % BC == 0), num_warps=nw)
    return y


# =====================================================================================================
# 3. gdn_prefill
# =====================================================================================================
@triton.jit
def _gdn_prep_kernel(QKV, A, Bb, A_LOG, DT_BIAS, RQ, RK, G, BETA, KQ,
                     H: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
    tok = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    base = QKV + tok * (3 * H * D) + offs_h[:, None] * D + offs_d[None, :]
    q = tl.load(base).to(tl.float32)
    k = tl.load(base + H * D).to(tl.float32)
    rq = (1.0 / tl.sqrt(tl.sum(q * q, axis=1) + 1e-6)) * SCALE
    rk = 1.0 / tl.sqrt(tl.sum(k * k, axis=1) + 1e-6)
    kq = tl.sum(q * k, axis=1) * rq * rk

    a = tl.load(A + tok * H + offs_h).to(tl.float32)
    b = tl.load(Bb + tok * H + offs_h).to(tl.float32)
    g = -tl.exp(tl.load(A_LOG + offs_h)) * _softplus(a + tl.load(DT_BIAS + offs_h))
    beta = tl.sigmoid(b)

    tl.store(RQ + tok * H + offs_h, rq)
    tl.store(RK + tok * H + offs_h, rk)
    tl.store(G + tok * H + offs_h, g)
    tl.store(BETA + tok * H + offs_h, beta)
    tl.store(KQ + tok * H + offs_h, kq)


@triton.jit
def _gdn_prefill_kernel(QKV, RQ, RK, G, BETA, KQ, O, ST, T,
                        H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr):
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    C: tl.constexpr = 3 * H * D

    offs_k = tl.arange(0, D)
    offs_v = pid_v * BV + tl.arange(0, BV)

    S = tl.zeros([D, BV], dtype=tl.float32)

    tok0 = (b * T).to(tl.int64)
    base0 = QKV + tok0 * C
    sc0 = tok0 * H + h
    q_c = tl.load(base0 + h * D + offs_k)
    k_c = tl.load(base0 + H * D + h * D + offs_k)
    v_c = tl.load(base0 + 2 * H * D + h * D + offs_v)
    rq_c = tl.load(RQ + sc0)
    rk_c = tl.load(RK + sc0)
    g_c = tl.load(G + sc0)
    be_c = tl.load(BETA + sc0)
    kq_c = tl.load(KQ + sc0)

    for t in range(T):
        has = (t + 1) < T
        tokn = (b * T + t + 1).to(tl.int64)
        basen = QKV + tokn * C
        scn = tokn * H + h
        q_n = tl.load(basen + h * D + offs_k, mask=has, other=0.0)
        k_n = tl.load(basen + H * D + h * D + offs_k, mask=has, other=0.0)
        v_n = tl.load(basen + 2 * H * D + h * D + offs_v, mask=has, other=0.0)
        rq_n = tl.load(RQ + scn, mask=has, other=0.0)
        rk_n = tl.load(RK + scn, mask=has, other=0.0)
        g_n = tl.load(G + scn, mask=has, other=0.0)
        be_n = tl.load(BETA + scn, mask=has, other=0.0)
        kq_n = tl.load(KQ + scn, mask=has, other=0.0)

        q = q_c.to(tl.float32) * rq_c
        k = k_c.to(tl.float32) * rk_c
        v = v_c.to(tl.float32)

        S = S * tl.exp(g_c)                          # decay in place
        kv = tl.sum(S * k[:, None], axis=0)          # S'^T k
        qs = tl.sum(S * q[:, None], axis=0)          # S'^T q (independent of the line above)
        delta = (v - kv) * be_c
        o = qs + delta * kq_c                        # = S''^T q
        tokc = (b * T + t).to(tl.int64)
        tl.store(O + (tokc * H + h) * D + offs_v, o.to(tl.bfloat16))
        S = S + k[:, None] * delta[None, :]

        q_c = q_n
        k_c = k_n
        v_c = v_n
        rq_c = rq_n
        rk_c = rk_n
        g_c = g_n
        be_c = be_n
        kq_c = kq_n

    st_ptr = ST + (pid_bh.to(tl.int64) * D + offs_k[:, None]) * D + offs_v[None, :]
    tl.store(st_ptr, S)


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o, state)."""
    B, T, C = qkv.shape
    H, D = H_FIXED, D_FIXED
    dev = qkv.device
    rq = torch.empty((B * T, H), device=dev, dtype=torch.float32)
    rk = torch.empty_like(rq)
    g = torch.empty_like(rq)
    beta = torch.empty_like(rq)
    kq = torch.empty_like(rq)
    o = torch.empty((B, T, H, D), device=dev, dtype=torch.bfloat16)
    state = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)

    _gdn_prep_kernel[(B * T,)](qkv, a, b, A_log, dt_bias, rq, rk, g, beta, kq,
                               H, D, D ** -0.5, num_warps=4)

    BV, nw = GDN_PREFILL_CFG
    _gdn_prefill_kernel[(D // BV, B * H)](qkv, rq, rk, g, beta, kq, o, state, T,
                                          H, D, BV, num_warps=nw)
    return o, state


# =====================================================================================================
# 4. gdn_decode
# =====================================================================================================
@triton.jit
def _gdn_decode_kernel(QKV, A, Bb, A_LOG, DT_BIAS, ST, O,
                       H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr, SCALE: tl.constexpr):
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    C: tl.constexpr = 3 * H * D

    offs_k = tl.arange(0, D)
    offs_v = pid_v * BV + tl.arange(0, BV)
    base = QKV + b.to(tl.int64) * C

    q = tl.load(base + h * D + offs_k).to(tl.float32)
    k = tl.load(base + H * D + h * D + offs_k).to(tl.float32)
    v = tl.load(base + 2 * H * D + h * D + offs_v).to(tl.float32)
    q = q * ((1.0 / tl.sqrt(tl.sum(q * q, axis=0) + 1e-6)) * SCALE)
    k = k * (1.0 / tl.sqrt(tl.sum(k * k, axis=0) + 1e-6))
    kq = tl.sum(k * q, axis=0)

    a = tl.load(A + pid_bh).to(tl.float32)
    bb = tl.load(Bb + pid_bh).to(tl.float32)
    g = -tl.exp(tl.load(A_LOG + h)) * _softplus(a + tl.load(DT_BIAS + h))
    beta = tl.sigmoid(bb)

    st_ptr = ST + (pid_bh.to(tl.int64) * D + offs_k[:, None]) * D + offs_v[None, :]
    Sp = tl.load(st_ptr) * tl.exp(g)
    kv = tl.sum(Sp * k[:, None], axis=0)
    qs = tl.sum(Sp * q[:, None], axis=0)
    delta = (v - kv) * beta
    o = qs + delta * kq

    tl.store(st_ptr, Sp + k[:, None] * delta[None, :])
    tl.store(O + pid_bh * D + offs_v, o.to(tl.bfloat16))


def decode_cfg(B):
    return GDN_DECODE_CFG["large" if B >= 16 else "small"]


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, state [B,H,D,D] fp32 (in place) -> o [B,H,D] bf16."""
    B = qkv.shape[0]
    H, D = H_FIXED, D_FIXED
    o = torch.empty((B, H, D), device=qkv.device, dtype=torch.bfloat16)
    BV, nw = decode_cfg(B)
    _gdn_decode_kernel[(D // BV, B * H)](qkv, a, b, A_log, dt_bias, state, o, H, D, BV,
                                         D ** -0.5, num_warps=nw)
    return o


# =====================================================================================================
# 5. gated_rmsnorm
# =====================================================================================================
@triton.jit
def _gated_rmsnorm_fast_kernel(X, Z, W, Y, D: tl.constexpr, eps, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    offs = rows[:, None].to(tl.int64) * D + cols[None, :]

    x = tl.load(X + offs).to(tl.float32)
    z = tl.load(Z + offs).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)

    ms = tl.sum(x * x, axis=1) / D
    r = 1.0 / tl.sqrt(ms + eps)
    y = x * r[:, None] * w[None, :] * (z * tl.sigmoid(z))
    tl.store(Y + offs, y.to(tl.bfloat16))


@triton.jit
def _gated_rmsnorm_kernel(X, Z, W, Y, N, eps, D: tl.constexpr, BD: tl.constexpr,
                          ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BD)
    mask = (rows < N)[:, None] & (cols < D)[None, :]
    offs = rows[:, None].to(tl.int64) * D + cols[None, :]

    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(Z + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=cols < D, other=0.0).to(tl.float32)

    ms = tl.sum(x * x, axis=1) / D
    r = 1.0 / tl.sqrt(ms + eps)
    y = x * r[:, None] * w[None, :] * (z * tl.sigmoid(z))
    tl.store(Y + offs, y.to(tl.bfloat16), mask=mask)


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    N, D = x.shape
    y = torch.empty_like(x)
    ROWS, nw = RMS_CFG
    if D & (D - 1) == 0 and N % ROWS == 0:
        _gated_rmsnorm_fast_kernel[(N // ROWS,)](x, z, weight, y, D, float(eps), ROWS,
                                                 num_warps=nw)
    else:
        _gated_rmsnorm_kernel[(triton.cdiv(N, ROWS),)](x, z, weight, y, N, float(eps), D,
                                                       triton.next_power_of_2(D), ROWS,
                                                       num_warps=nw)
    return y
