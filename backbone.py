"""Part 2: the backbone shell (projections, MLP, attention, norms, caches, CUDA graph).

  * every GEMM and the attention run in fp16 (weights converted once, in __init__); the residual stream stays bf16;
  * projections that read the same input are packed into one GEMM;
  * the elementwise glue (residual add + RMSNorm, SwiGLU, gated RMSNorm) is three small Triton kernels;
  * caches are preallocated and the position lives on the GPU, so one decode step is captured in a CUDA graph.
The Gated DeltaNet mixer is in zerocopy.py, the int8 decode projections in int8_linear.py.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from gdnbench.model import rmsnorm_zc, rotate_half

_KIND = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}


@triton.jit
def _add_rmsnorm_kernel(H, DELTA, W, HOUT, XOUT, eps, D: tl.constexpr, BD: tl.constexpr,
                        HAS_DELTA: tl.constexpr, RES_BF16: tl.constexpr, OUT_KIND: tl.constexpr):
    """residual add + zero-centred RMSNorm.   h' = h + delta (rounded to the residual dtype);  x = h' * rsqrt(mean(h'^2)+eps) * (1+w)
    W is the pre-computed fp32 (1 + w).  One row per program."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    m = cols < D
    h = tl.load(H + row * D + cols, mask=m, other=0.0).to(tl.float32)
    if HAS_DELTA:
        d = tl.load(DELTA + row * D + cols, mask=m, other=0.0).to(tl.float32)
        h = h + d
        if RES_BF16:
            hb = h.to(tl.bfloat16)
            tl.store(HOUT + row * D + cols, hb, mask=m)
            h = hb.to(tl.float32)
        else:
            tl.store(HOUT + row * D + cols, h, mask=m)
    var = tl.sum(h * h, axis=0) / D
    r = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=m, other=0.0)
    y = h * r * w
    if OUT_KIND == 0:
        tl.store(XOUT + row * D + cols, y.to(tl.float16), mask=m)
    elif OUT_KIND == 1:
        tl.store(XOUT + row * D + cols, y.to(tl.bfloat16), mask=m)
    else:
        tl.store(XOUT + row * D + cols, y, mask=m)


@triton.jit
def _swiglu_kernel(GU, OUT, I: tl.constexpr, BLOCK: tl.constexpr, OUT_KIND: tl.constexpr):
    """out[n, :] = silu(gu[n, :I]) * gu[n, I:]     (gate|up packed in one GEMM output)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < I
    g = tl.load(GU + row * (2 * I) + cols, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + row * (2 * I) + I + cols, mask=m, other=0.0).to(tl.float32)
    y = g * tl.sigmoid(g) * u
    if OUT_KIND == 0:
        tl.store(OUT + row * I + cols, y.to(tl.float16), mask=m)
    elif OUT_KIND == 1:
        tl.store(OUT + row * I + cols, y.to(tl.bfloat16), mask=m)
    else:
        tl.store(OUT + row * I + cols, y, mask=m)


@triton.jit
def _gated_norm_kernel(O, Z, W, Y, NROWS, SZ, eps, ZOFF: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                       ROWS: tl.constexpr, OUT_KIND: tl.constexpr):
    """y = w * o * rsqrt(mean(o^2)+eps) * silu(z) per (token, head) row.  o: [tokens*H, D] contiguous;
    z: read in place from the packed projection output (row stride SZ, column offset ZOFF)."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    rm = rows < NROWS
    r64 = rows.to(tl.int64)
    tok = r64 // H
    head = r64 % H
    mask = rm[:, None]
    o = tl.load(O + r64[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    z = tl.load(Z + (tok * SZ + ZOFF + head * D)[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols)
    ms = tl.sum(o * o, axis=1) / D
    r = 1.0 / tl.sqrt(ms + eps)
    y = o * r[:, None] * w[None, :] * (z * tl.sigmoid(z))
    if OUT_KIND == 0:
        tl.store(Y + r64[:, None] * D + cols[None, :], y.to(tl.float16), mask=mask)
    elif OUT_KIND == 1:
        tl.store(Y + r64[:, None] * D + cols[None, :], y.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Y + r64[:, None] * D + cols[None, :], y, mask=mask)


class Backbone:
    """Qwen3.5-0.8B with fp16 tensor-core GEMMs and a CUDA-graph decode step. Same interface as gdnbench.backbone.SlotBackbone."""

    def __init__(self, weights, dims, cdt=None, rdt=None, sdt=None, fused=None, graph=None):
        W, d = weights, dims
        self.dims = d
        dev = W["embed_tokens.weight"].device
        self.dev = dev
        on_cuda = dev.type == "cuda"
        self.cdt = cdt or (torch.float16 if on_cuda else torch.float32)     # GEMM / attention dtype
        self.rdt = rdt or (torch.bfloat16 if on_cuda else torch.float32)       # residual stream dtype
        self.sdt = sdt or (torch.bfloat16 if on_cuda else torch.float32)       # slot-kernel dtype
        self.fused = on_cuda if fused is None else fused
        self.use_graph = on_cuda if graph is None else graph
        self.kind = _KIND[self.cdt]
        self.eps = float(d.eps)
        cdt = self.cdt

        self.embed = W["embed_tokens.weight"].to(cdt).contiguous()             # lookup AND tied LM head
        self.Dm = self.embed.shape[1]
        self.final_w = (1.0 + W["norm.weight"].float()).contiguous()
        self.layers = []
        self.H = None
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = {"type": t,
                 "in_w": (1.0 + W[p + "input_layernorm.weight"].float()).contiguous(),
                 "post_w": (1.0 + W[p + "post_attention_layernorm.weight"].float()).contiguous(),
                 "gu": torch.cat([W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"]], 0).to(cdt).contiguous(),
                 "down": W[p + "mlp.down_proj.weight"].to(cdt).contiguous()}
            L["I"] = W[p + "mlp.gate_proj.weight"].shape[0]
            if t == "linear_attention":
                q = p + "linear_attn."
                H = W[q + "A_log"].numel()
                self.H = H
                C = W[q + "in_proj_qkv.weight"].shape[0]
                Z = W[q + "in_proj_z.weight"].shape[0]
                L.update(
                    wp=torch.cat([W[q + "in_proj_qkv.weight"], W[q + "in_proj_z.weight"],
                                  W[q + "in_proj_b.weight"], W[q + "in_proj_a.weight"]], 0).to(cdt).contiguous(),
                    C=C, Z=Z, off_b=C + Z, off_a=C + Z + H,
                    out=W[q + "out_proj.weight"].to(cdt).contiguous(),
                    conv_w=W[q + "conv1d.weight"].squeeze(1).to(self.sdt).contiguous(),
                    A_log=W[q + "A_log"].float().contiguous(),
                    dt_bias=W[q + "dt_bias"].float().contiguous(),
                    norm_w=W[q + "norm.weight"].float().contiguous())
            else:
                q = p + "self_attn."
                qr, kr = W[q + "q_proj.weight"].shape[0], W[q + "k_proj.weight"].shape[0]
                L.update(
                    wqkv=torch.cat([W[q + "q_proj.weight"], W[q + "k_proj.weight"], W[q + "v_proj.weight"]], 0)
                    .to(cdt).contiguous(), qr=qr, kr=kr,
                    o=W[q + "o_proj.weight"].to(cdt).contiguous(),
                    q_norm=W[q + "q_norm.weight"], k_norm=W[q + "k_norm.weight"])
            self.layers.append(L)
        self.inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=dev)
                                                / d.rotary_dim))
        # per-batch state
        self.graph = None
        self._out = None
        self.conv, self.ssm, self.kc, self.vc = {}, {}, {}, {}

    # ------------------------------------------------------------------ decode-path linear
    def _lin(self, x, w, key):
        """All projections go through here; int8_linear.Int8Mixin overrides it for decode-sized inputs."""
        return F.linear(x, w)

    # ------------------------------------------------------------------ glue ops (Triton or torch)
    def _add_norm(self, h, delta, w1):
        """h [N, D] residual dtype, delta [N, D] compute dtype or None -> (h' , x = norm(h')) ; x in compute dtype."""
        N, D = h.shape
        if self.fused:
            x = torch.empty((N, D), device=h.device, dtype=self.cdt)
            hout = h if delta is None else torch.empty_like(h)
            _add_rmsnorm_kernel[(N,)](h, h if delta is None else delta, w1, hout, x, self.eps, D,
                                      triton.next_power_of_2(D), delta is not None,
                                      self.rdt == torch.bfloat16, self.kind, num_warps=4)
            return hout, x
        if delta is not None:
            h = (h.float() + delta.float()).to(self.rdt)
        hf = h.float()
        x = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + self.eps) * w1).to(self.cdt)
        return h, x

    def _mlp(self, i, L, x):
        gu = self._lin(x, L["gu"], f"{i}.gu")                        # [N, 2I]
        I = L["I"]
        if self.fused:
            act = torch.empty((gu.shape[0], I), device=gu.device, dtype=self.cdt)
            _swiglu_kernel[(gu.shape[0], triton.cdiv(I, 512))](gu, act, I, 512, self.kind, num_warps=4)
        else:
            act = (F.silu(gu[:, :I].float()) * gu[:, I:].float()).to(self.cdt)
        return self._lin(act, L["down"], f"{i}.down")

    def _gated_norm(self, o, packed, L):
        """o [N*H, D] (slot dtype), z read from packed [N, *] at column offset L['C'] -> y [N, H*D] compute dtype."""
        H, Dv = self.H, self.dims.lin_dv
        N = packed.shape[0]
        if self.fused:
            y = torch.empty((N, H * Dv), device=o.device, dtype=self.cdt)
            _gated_norm_kernel[(triton.cdiv(N * H, 8),)](o, packed, L["norm_w"], y, N * H, packed.stride(0),
                                                         self.eps, L["C"], H, Dv, 8, self.kind, num_warps=4)
            return y
        z = packed[:, L["C"]:L["C"] + H * Dv].reshape(-1, Dv).float()
        of = o.reshape(-1, Dv).float()
        y = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps) * L["norm_w"] * F.silu(z)
        return y.to(self.cdt).reshape(N, H * Dv)

    # ------------------------------------------------------------------ mixers
    def _gdn(self, i, L, x, B, T, decode):
        raise NotImplementedError                                   # zerocopy.ZeroCopyMixin

    def _attend_cache(self, q, kc, vc, mask, scale):
        """Decode attention over the static cache; attention.AttentionMixin overrides it."""
        return F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask, scale=scale)

    def _attn(self, i, L, x, B, T, decode):
        d = self.dims
        nh, nkv, hd, g = d.n_heads, d.n_kv_heads, d.head_dim, d.n_heads // d.n_kv_heads
        packed = self._lin(x, L["wqkv"], f"{i}.wqkv")                # [N, qr + kr + kr]
        qr, kr = L["qr"], L["kr"]
        qg = packed[:, :qr].reshape(B, T, nh, 2 * hd)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1, 2)        # [B, nh, T, hd]
        k = rmsnorm_zc(packed[:, qr:qr + kr].reshape(B, T, nkv, hd), L["k_norm"], d.eps).transpose(1, 2)
        v = packed[:, qr + kr:].reshape(B, T, nkv, hd).transpose(1, 2)
        if decode:
            cos, sin = self.cos_tab.index_select(0, self.pos), self.sin_tab.index_select(0, self.pos)
        else:
            cos, sin = self.cos_tab[:T], self.sin_tab[:T]
        rd = d.rotary_dim
        c, s = cos[None, None], sin[None, None]
        q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
        k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
        if not decode:
            self.kc[i][:, :, :T] = k
            self.vc[i][:, :, :T] = v
            K, V = (k, v) if g == 1 else (k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1))
            out = F.scaled_dot_product_attention(q, K, V, is_causal=True, scale=hd ** -0.5)
            out = out.transpose(1, 2).reshape(B, T, -1)
        else:
            # one new token: write K/V at the device-side position, attend over the full (static) cache with a
            # position mask; the g query heads that share a KV head are laid out as g "query rows" of that head.
            self.kc[i].index_copy_(2, self.pos, k)
            self.vc[i].index_copy_(2, self.pos, v)
            q2 = q.reshape(B, nkv, g, hd)
            mask = (self.arL <= self.pos).view(1, 1, 1, -1)
            out = self._attend_cache(q2, self.kc[i], self.vc[i], mask, hd ** -0.5)
            out = out.reshape(B, 1, -1)
        out = out * torch.sigmoid(gate)
        return self._lin(out.reshape(B * T, -1), L["o"], f"{i}.o")

    # ------------------------------------------------------------------ whole model
    def _layers(self, h, B, T, decode):
        N = B * T
        h = h.reshape(N, self.Dm).contiguous()
        h, x = self._add_norm(h, None, self.layers[0]["in_w"])
        n = len(self.layers)
        for i, L in enumerate(self.layers):
            delta = self._gdn(i, L, x, B, T, decode) if L["type"] == "linear_attention" else \
                self._attn(i, L, x, B, T, decode)
            h, x = self._add_norm(h, delta, L["post_w"])
            delta = self._mlp(i, L, x)
            if i == n - 1:
                break
            h, x = self._add_norm(h, delta, self.layers[i + 1]["in_w"])
        if T > 1:                                                   # only the last position feeds the LM head
            h = h.view(B, T, -1)[:, -1].contiguous()
            delta = delta.view(B, T, -1)[:, -1].contiguous()
        _, x = self._add_norm(h, delta, self.final_w)
        return self._lin(x, self.embed, "head")                     # [B, vocab]

    @torch.no_grad()
    def _step(self):
        """one decode step from self.tok_buf; uses only device-resident position state (graph-capturable)."""
        B = self.B
        h = F.embedding(self.tok_buf.view(B, 1), self.embed).to(self.rdt)
        logits = self._layers(h, B, 1, True)
        self.pos.add_(1)
        return logits

    def _release(self):
        self.graph = None
        self._out = None
        self.conv, self.ssm, self.kc, self.vc = {}, {}, {}, {}
        self.cos_tab = self.sin_tab = self.pos = self.arL = self.tok_buf = None

    @torch.no_grad()
    def prefill(self, input_ids, max_len):
        self._release()
        d = self.dims
        B, T = input_ids.shape
        self.B, self.T, self.max_len = B, T, max_len
        dev = self.dev
        for i, t in enumerate(d.layer_types):
            if t != "linear_attention":
                self.kc[i] = torch.zeros(B, d.n_kv_heads, max_len, d.head_dim, device=dev, dtype=self.cdt)
                self.vc[i] = torch.zeros_like(self.kc[i])
        pos = torch.arange(max_len, device=dev, dtype=torch.float)
        freqs = pos[:, None] * self.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_tab, self.sin_tab = emb.cos().to(self.cdt), emb.sin().to(self.cdt)
        self.pos = torch.full((1,), T, device=dev, dtype=torch.long)
        self.arL = torch.arange(max_len, device=dev)
        self.tok_buf = torch.zeros(B, device=dev, dtype=torch.long)
        h = F.embedding(input_ids, self.embed).to(self.rdt)
        logits = self._layers(h, B, T, False)
        if self.use_graph and max_len > T:
            self._build_graph()
        return logits

    @torch.no_grad()
    def decode(self, input_ids):
        self.tok_buf.copy_(input_ids.reshape(-1))
        if self.graph is not None:
            self.graph.replay()
            return self._out.clone()
        return self._step()

    # ------------------------------------------------------------------ CUDA graph of one decode step
    def _build_graph(self):
        """Captured at the end of prefill (untimed in every scenario that decodes). Warm-up mutates the caches, so
        they are snapshotted first and restored afterwards; capture itself executes nothing. Any failure falls back
        to the eager step."""
        tensors = [self.pos] + list(self.conv.values()) + list(self.ssm.values()) \
            + list(self.kc.values()) + list(self.vc.values())
        snaps = None
        try:
            snaps = [t.clone() for t in tensors]
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._step()
            torch.cuda.current_stream().wait_stream(side)
            for t, c in zip(tensors, snaps):
                t.copy_(c)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = self._step()
            self._out, self.graph = out, g
        except Exception:                                           # noqa: BLE001
            self.graph, self._out = None, None
            if snaps is not None:
                for t, c in zip(tensors, snaps):
                    t.copy_(c)
        finally:
            snaps = None
