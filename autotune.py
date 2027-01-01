"""One-time selection of kernel variants and launch configurations for the current GPU.

tune_kernels() runs once when solution.py is imported, tune_int8() and tune_attention() once in Backbone.__init__. None is
inside a timed region. Both use synthetic random inputs only. A candidate replaces the default only if it is faster by a margin AND, where
it is a different algorithm, reproduces the default's output. Any error leaves the defaults in place.
Nothing is cached between calls: the result is a handful of launch constants in our own modules.

MODE: "auto"  measure (default, what is submitted)
      "off"   defaults only
      "force" use the chunkwise prefill for T >= 64, int8 for every decode projection and our attention regardless of speed. For checking
              the correctness of those paths on a GPU where they would not be selected: GDN_TUNE=force python evaluate.py ...
"""
import os
import statistics

import torch
import attention as at
import gdn_kernels as base
import gdn_chunked as gc
import gdn_prefill as gp
import int8_linear as q8
import zerocopy as zc

MODE = os.environ.get("GDN_TUNE", "auto")
REPORT = {}                          # what was chosen, for logging: python autotune.py
MARGIN = 0.97
REPS = 7


class _Clock:
    """GPU time of a launch: launch overhead hidden behind a busy GPU, L2 flushed before each measurement."""

    def __init__(self, dev):
        self.busy = torch.ones((2048, 2048), device=dev)
        self.flush = torch.zeros(96 << 20, device=dev, dtype=torch.uint8)

    def __call__(self, fns, reps=REPS):
        """dict name -> callable, the default first; returns dict name -> median ms. Candidates are interleaved.
        A candidate this GPU cannot run (for example too much shared memory) is dropped; the default must run."""
        default, usable = next(iter(fns)), {}
        for n, f in fns.items():
            try:
                f()                  # compile and warm up
                f()
                usable[n] = f
            except Exception:                                       # noqa: BLE001
                if n == default:
                    raise
        fns = usable
        ev = {n: [] for n in fns}
        for _ in range(reps):
            for n, f in fns.items():
                torch.mm(self.busy, self.busy)
                self.flush.add_(1)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                f()
                e1.record()
                ev[n].append((e0, e1))
        torch.cuda.current_stream().synchronize()
        return {n: statistics.median(a.elapsed_time(b) for a, b in v) for n, v in ev.items()}


def _best(times, default, margin=MARGIN):
    n = min(times, key=times.get)
    return n if times[n] < margin * times[default] else default


def _close(x, y, tol):
    x, y = x.float(), y.float()
    return bool(torch.isfinite(x).all()) and ((x - y).norm() / y.norm().clamp_min(1e-12)).item() < tol


def _with(mod, name, value, fn):
    """fn() with a module constant of ours temporarily set to `value`."""
    def run():
        old = getattr(mod, name)
        setattr(mod, name, value)
        try:
            return fn()
        finally:
            setattr(mod, name, old)
    return run


def _inputs(B, T, dev, gen):
    r = lambda *s: torch.randn(*s, device=dev, generator=gen)
    qkv = (r(B, T, 6144) * 0.5).to(torch.bfloat16)
    a, b = r(B, T, 16).to(torch.bfloat16), r(B, T, 16).to(torch.bfloat16)
    return qkv, a, b, r(16) * 0.5, r(16) - 4.0


def _tune_prefill(clock, dev, gen):
    # the chunkwise path must reproduce the token-by-token kernel, including a partial last chunk and the numerically
    # hard case: nearly parallel keys, strong writes and slow decay
    for B, T, hard in ((2, 197, False), (1, 330, True)):
        x = _inputs(B, T, dev, gen)
        if hard:
            qkv, a, b, al, dt = x
            x = ((qkv * 0.2 + qkv[:, :1] * 0.8).contiguous(), a, b + 3, al, dt - 5)
        (o0, s0), (o1, s1) = gp.gdn_prefill_strided(*x), gp.gdn_prefill_chunked(*x)
        if not (_close(o1, o0, 7e-3) and _close(s1, s0, 7e-3)):
            REPORT["gdn_prefill"] = "chunkwise rejected: does not match"
            return
    # one sequence leaves the GPU partly idle, a batch fills it: the two regimes are measured separately
    for regime, shapes in (("small", ((1, 4096), (1, 1024), (1, 256))), ("large", ((8, 4096), (64, 512), (16, 256)))):
        x = _inputs(*(shapes[0] if regime == "small" else shapes[1]), dev, gen)
        t = clock({c: _with(gc, "STATE_CFG", {regime: c}, lambda: gp.gdn_prefill_chunked(*x))
                   for c in ((32, 4), (16, 4), (16, 2))}, 5)
        gc.STATE_CFG[regime] = _best(t, gc.STATE_CFG[regime])
        REPORT[f"chunk_state {regime}"] = (gc.STATE_CFG[regime], t)
        for B, T in shapes:          # longest first; stop at the first length where the chunkwise kernels lose
            x = _inputs(B, T, dev, gen)
            t = clock({"scalar": lambda: gp.gdn_prefill_strided(*x), "chunk": lambda: gp.gdn_prefill_chunked(*x)}, 5)
            REPORT[f"gdn_prefill {B}x{T}"] = t
            if _best(t, "scalar") != "chunk":
                break
            gp.CHUNK_MIN_T[regime] = T


def _tune_decode(clock, dev, gen):
    for regime, B in (("small", 1), ("large", 64)):
        qkv, a, b, al, dt = _inputs(B, 1, dev, gen)
        qkv, a, b = qkv[:, 0].contiguous(), a[:, 0].contiguous(), b[:, 0].contiguous()
        st = torch.randn(B, 16, 128, 128, device=dev, generator=gen)
        cands = ((32, 1), (16, 1), (16, 2)) if B == 1 else ((8, 4), (16, 4), (8, 2))
        t = clock({c: _with(base, "GDN_DECODE_CFG", {regime: c}, lambda: base.gdn_decode(qkv, a, b, al, dt, st))
                   for c in cands}, 11)
        base.GDN_DECODE_CFG[regime] = _best(t, base.GDN_DECODE_CFG[regime])
        REPORT[f"gdn_decode B={B}"] = (base.GDN_DECODE_CFG[regime], t)


def _tune_simple(clock, dev, gen):
    r = lambda *s: torch.randn(*s, device=dev, generator=gen).to(torch.bfloat16)
    w = r(6144, 4)
    x = r(1, 4096, 6144)
    t = clock({c: _with(base, "CONV_PREFILL_CFG", c, lambda: base.conv1d_prefill(x, w))
               for c in ((64, 64, 8), (64, 64, 4), (32, 128, 4))})
    base.CONV_PREFILL_CFG = _best(t, base.CONV_PREFILL_CFG)
    REPORT["conv1d_prefill"] = (base.CONV_PREFILL_CFG, t)
    x1, cs = r(256, 6144), r(256, 6144, 4)
    t = clock({c: _with(base, "CONV_DECODE_CFG", c, lambda: base.conv1d_decode(x1, cs, w))
               for c in ((128, 4), (128, 1), (256, 4))}, 11)
    base.CONV_DECODE_CFG = _best(t, base.CONV_DECODE_CFG)
    REPORT["conv1d_decode"] = (base.CONV_DECODE_CFG, t)
    y, z, wn = r(262144, 128), r(262144, 128), torch.ones(128, device=dev)
    t = clock({c: _with(base, "RMS_CFG", c, lambda: base.gated_rmsnorm(y, z, wn, 1e-6))
               for c in ((8, 8), (8, 4), (16, 4), (4, 4))})
    base.RMS_CFG = _best(t, base.RMS_CFG)
    REPORT["gated_rmsnorm"] = (base.RMS_CFG, t)


@torch.no_grad()
def tune_kernels():
    if MODE == "force":
        gp.CHUNK_MIN_T.update(small=64, large=64)
        return
    if MODE != "auto" or not torch.cuda.is_available():
        return
    try:
        dev = torch.device("cuda", torch.cuda.current_device())
        clock, gen = _Clock(dev), torch.Generator(device=dev).manual_seed(0)
    except Exception as e:                                          # noqa: BLE001
        REPORT["error"] = repr(e)
        return
    for step in (_tune_prefill, _tune_decode, _tune_simple):
        try:
            step(clock, dev, gen)
        except Exception as e:                                      # noqa: BLE001
            REPORT[step.__name__] = f"defaults kept: {e!r}"
            if step is _tune_prefill:
                gp.CHUNK_MIN_T.update(small=None, large=None)


@torch.no_grad()
def tune_int8(model):
    """kind -> (use int8 for one row, use int8 for 2..64 rows)."""
    if MODE == "off" or not model.INT8_SCOPE:
        return {}
    sample = {}
    for key, w in model.weight_items():
        kind = key.split(".")[-1]
        if kind in model.INT8_SCOPE and q8.supported(w):
            sample.setdefault(kind, w)
    if MODE == "force":
        return {k: (True, True) for k in sample}
    use = {}
    try:
        F = torch.nn.functional
        clock, gen = _Clock(model.dev), torch.Generator(device=model.dev).manual_seed(0)
        rnd = lambda m, w: torch.randn(m, w.shape[1], device=model.dev, generator=gen).to(w.dtype)
        w = sample["gu"]
        q, x = q8.quantize(w), rnd(1, w)
        t = clock({c: (lambda c=c: q8.linear(x, *q, gemv_cfg=c)) for c in ((64, 4), (64, 2), (128, 4))}, 11)
        q8.GEMV_CFG = _best(t, q8.GEMV_CFG)
        REPORT["int8 gemv"] = (q8.GEMV_CFG, t)
        for kind, w in sample.items():
            q = q8.quantize(w)
            pick = []
            for m in (1, 64):
                x = rnd(m, w)
                same = _close(q8.linear(x, *q), F.linear(x, w), 3e-2)
                t = clock({"fp16": lambda: F.linear(x, w), "int8": lambda: q8.linear(x, *q)}, 9)
                pick.append(same and _best(t, "fp16", 0.95) == "int8")
                REPORT[f"int8 {kind} rows={m}"] = (pick[-1], t)
            use[kind] = tuple(pick)
            del q
        # launch configuration of the fp16-state decode kernel
        B, H, D = 64, 16, 128
        r = lambda *s: torch.randn(*s, device=model.dev, generator=gen)
        qkv, ab, st = r(B, 6144).half(), r(B, 16).half(), r(B, H, D, D).half()
        al, o = r(16), torch.empty((B, H, D), device=model.dev, dtype=torch.bfloat16)
        cur = zc.STATE16_CFG["large"]
        t = clock({(bv, nw): (lambda bv=bv, nw=nw: zc._gdn_decode_strided[(D // bv, B * H)](
            qkv, ab, ab, al, al, st, o, 16, 16, H, D, bv, D ** -0.5, num_warps=nw))
            for bv, nw in ((16, 4), (16, 2), (8, 4), (32, 4))}, 9)
        zc.STATE16_CFG["large"] = _best(t, cur)
        REPORT["gdn_decode fp16 state B=64"] = (zc.STATE16_CFG["large"], t)
    except Exception as e:                                          # noqa: BLE001
        REPORT["tune_int8"] = f"stopped: {e!r}"
    return use


@torch.no_grad()
def tune_attention(model):
    """Our decode attention against PyTorch SDPA, for one long sequence and for a large batch."""
    if MODE == "off":
        return
    if MODE == "force":
        at.ATTN_CFG.update(small=(32, 8), large=(32, 8))
        return
    try:
        dev, d = model.dev, model.dims
        nkv, hd, g = d.n_kv_heads, d.head_dim, d.n_heads // d.n_kv_heads
        clock, gen = _Clock(dev), torch.Generator(device=dev).manual_seed(0)
        F = torch.nn.functional
        for regime, B, L in (("small", 1, 4128), ("large", 64, 1056)):
            r = lambda *s: torch.randn(*s, device=dev, generator=gen).to(torch.float16)
            q, k, v = r(B, nkv, g, hd), r(B, nkv, L, hd), r(B, nkv, L, hd)
            pos = torch.full((1,), L - 20, device=dev, dtype=torch.long)
            mask = (torch.arange(L, device=dev) <= pos).view(1, 1, 1, -1)
            sdpa = lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=hd ** -0.5)
            fns = {c: (lambda c=c: at.attend(q, k, v, pos, hd ** -0.5, c)) for c in ((32, 8), (32, 4), (64, 4), (64, 8), (16, 4))}
            if not _close(at.attend(q, k, v, pos, hd ** -0.5, (32, 8)), sdpa(), 2e-2):
                REPORT[f"attention {regime}"] = "ours rejected: does not match"
                continue
            t = clock({"sdpa": sdpa, **fns}, 9)
            pick = _best(t, "sdpa")
            at.ATTN_CFG[regime] = None if pick == "sdpa" else pick
            REPORT[f"attention {regime}"] = (pick, t)
    except Exception as e:                                          # noqa: BLE001
        at.ATTN_CFG.update(small=None, large=None)
        REPORT["tune_attention"] = f"defaults kept: {e!r}"


def report():
    for k, v in REPORT.items():
        print(f"{k:32s} {v}")


if __name__ == "__main__":
    import autotune                  # the module the submission uses, not this __main__ copy
    autotune.tune_kernels()
    autotune.report()
