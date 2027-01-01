"""Part 2: the Gated DeltaNet mixer without copies.

The kernels read q/k/v, a and b in place from the packed fp16 projection output with a row stride, instead of
converting and copying them first.
"""
import torch
import triton
import triton.language as tl
import gdn_kernels as base
import gdn_prefill as gp


@triton.jit
def _conv_prefill_strided(X, W, Y, S, T, C, SX, NT, BT: tl.constexpr, BC: tl.constexpr):
    """Depthwise causal conv + SiLU. X rows are SX elements apart; Y [B,T,C], S [B,C,4] contiguous."""
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    tc = pid_t * BT + tl.arange(0, BT)
    cc = pid_c * BC + tl.arange(0, BC)
    m_t = tc < T
    m_c = cc < C
    jr = tl.arange(0, 4)
    w4 = tl.load(W + cc[:, None] * 4 + jr[None, :], mask=m_c[:, None], other=0.0).to(tl.float32)
    xb = X + b * T * SX
    acc = tl.zeros((BT, BC), tl.float32)
    for j in tl.static_range(4):
        st = tc - 3 + j
        mrow = m_t & (st >= 0)
        xv = tl.load(xb + st[:, None] * SX + cc[None, :], mask=mrow[:, None] & m_c[None, :], other=0.0)
        wj = tl.sum(tl.where(jr[None, :] == j, w4, 0.0), axis=1)
        acc += xv.to(tl.float32) * wj[None, :]
    y = acc * tl.sigmoid(acc)
    tl.store(Y + b * T * C + tc[:, None] * C + cc[None, :], y.to(Y.dtype.element_ty),
             mask=m_t[:, None] & m_c[None, :])
    if pid_t == NT - 1:
        jt = T - 4 + jr
        sv = tl.load(xb + jt[:, None] * SX + cc[None, :], mask=(jt >= 0)[:, None] & m_c[None, :], other=0.0)
        tl.store(S + b * C * 4 + cc[None, :] * 4 + jr[:, None], sv.to(S.dtype.element_ty), mask=m_c[None, :])


@triton.jit
def _conv_decode_strided(X, ST, W, Y, SX, C, BC: tl.constexpr):
    b = tl.program_id(1).to(tl.int64)
    cc = tl.program_id(0) * BC + tl.arange(0, BC)
    m = cc < C
    sp = ST + b * C * 4 + cc * 4
    s1 = tl.load(sp + 1, mask=m, other=0.0)
    s2 = tl.load(sp + 2, mask=m, other=0.0)
    s3 = tl.load(sp + 3, mask=m, other=0.0)
    x = tl.load(X + b * SX + cc, mask=m, other=0.0)
    wp = W + cc * 4
    y = (tl.load(wp, mask=m, other=0.0).to(tl.float32) * s1.to(tl.float32)
         + tl.load(wp + 1, mask=m, other=0.0).to(tl.float32) * s2.to(tl.float32)
         + tl.load(wp + 2, mask=m, other=0.0).to(tl.float32) * s3.to(tl.float32)
         + tl.load(wp + 3, mask=m, other=0.0).to(tl.float32) * x.to(tl.float32))
    tl.store(sp, s1, mask=m)
    tl.store(sp + 1, s2, mask=m)
    tl.store(sp + 2, s3, mask=m)
    tl.store(sp + 3, x.to(ST.dtype.element_ty), mask=m)
    tl.store(Y + b * C + cc, (y * tl.sigmoid(y)).to(Y.dtype.element_ty), mask=m)


@triton.jit
def _gdn_decode_strided(QKV, A, Bb, A_LOG, DT_BIAS, ST, O, SA, SB,
                        H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr, SCALE: tl.constexpr):
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H).to(tl.int64)
    h = pid_bh % H
    offs_k = tl.arange(0, D)
    offs_v = pid_v * BV + tl.arange(0, BV)
    p = QKV + b * (3 * H * D)
    q = tl.load(p + h * D + offs_k).to(tl.float32)
    k = tl.load(p + H * D + h * D + offs_k).to(tl.float32)
    v = tl.load(p + 2 * H * D + h * D + offs_v).to(tl.float32)
    q = q * ((1.0 / tl.sqrt(tl.sum(q * q, axis=0) + 1e-6)) * SCALE)
    k = k * (1.0 / tl.sqrt(tl.sum(k * k, axis=0) + 1e-6))
    x = tl.load(A + b * SA + h).to(tl.float32) + tl.load(DT_BIAS + h)
    g = -tl.exp(tl.load(A_LOG + h)) * (tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x))))
    beta = tl.sigmoid(tl.load(Bb + b * SB + h).to(tl.float32))
    sp = ST + (pid_bh.to(tl.int64) * D + offs_k[:, None]) * D + offs_v[None, :]
    S = tl.load(sp).to(tl.float32) * tl.exp(g)
    delta = (v - tl.sum(S * k[:, None], axis=0)) * beta
    o = tl.sum(S * q[:, None], axis=0) + delta * tl.sum(k * q, axis=0)
    tl.store(sp, (S + k[:, None] * delta[None, :]).to(ST.dtype.element_ty))
    tl.store(O + pid_bh * D + offs_v, o.to(O.dtype.element_ty))


# (value columns, warps) of the decode kernel when the state is fp16; may be replaced by autotune.py
STATE16_CFG = {"small": (32, 1), "large": (16, 4)}


class ZeroCopyMixin:
    # The backbone keeps the recurrent state in fp16 between decode steps (arithmetic stays fp32). A decode step reads
    # and rewrites every state, so this halves the largest memory stream of batched decode.
    STATE_DTYPE = torch.float16

    def _gdn(self, i, L, x, B, T, decode):
        H, C = self.H, L["C"]
        packed = self._lin(x, L["wp"], f"{i}.wp").contiguous()     # [N, C + Z + 2H]
        a = packed[:, L["off_a"]:L["off_a"] + H]                   # strided views, no copy
        b = packed[:, L["off_b"]:L["off_b"] + H]
        if not decode:
            o = self._gdn_prefill_part(i, L, packed, a.view(B, T, H), b.view(B, T, H), B, T)
        else:
            o = self._gdn_decode_part(i, L, packed, a, b, B)
        y = self._gated_norm(o.reshape(-1, self.dims.lin_dv), packed, L)
        return self._lin(y, L["out"], f"{i}.out")

    def _gdn_prefill_part(self, i, L, packed, a, b, B, T):
        C = L["C"]
        y = torch.empty((B, T, C), device=packed.device, dtype=self.cdt)
        cs = torch.empty((B, C, 4), device=packed.device, dtype=self.cdt)
        BT, BC, nw = base.CONV_PREFILL_CFG
        NT = triton.cdiv(T, BT)
        _conv_prefill_strided[(triton.cdiv(C, BC), NT, B)](packed, L["conv_w"], y, cs, T, C, packed.stride(0), NT,
                                                           BT, BC, num_warps=nw)
        self.conv[i] = cs
        o, state = gp.gdn_prefill(y, a, b, L["A_log"], L["dt_bias"])
        self.ssm[i] = state if self.STATE_DTYPE == torch.float32 else state.clamp_(-65504, 65504).to(self.STATE_DTYPE)
        return o

    def _gdn_decode_part(self, i, L, packed, a, b, B):
        C, H, D = L["C"], self.H, 128
        q1 = torch.empty((B, C), device=packed.device, dtype=self.cdt)
        _conv_decode_strided[(triton.cdiv(C, 128), B)](packed, self.conv[i], L["conv_w"], q1, packed.stride(0), C,
                                                       128, num_warps=4)
        o = torch.empty((B, H, D), device=packed.device, dtype=torch.bfloat16)
        cfg = base.GDN_DECODE_CFG if self.STATE_DTYPE == torch.float32 else STATE16_CFG
        BV, nw = cfg["large" if B >= 16 else "small"]
        _gdn_decode_strided[(D // BV, B * H)](q1, a, b, L["A_log"], L["dt_bias"], self.ssm[i], o,
                                              a.stride(0), b.stride(0), H, D, BV, D ** -0.5, num_warps=nw)
        return o
