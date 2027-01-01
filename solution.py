"""Gated DeltaNet Kernel Challenge submission: the five kernels and the backbone.

gdn_kernels.py   conv1d_prefill, conv1d_decode, gdn_decode, gated_rmsnorm, token-by-token prefill
gdn_chunked.py   chunkwise prefill on tensor cores         gdn_prefill.py   choice between the two by B and T
backbone.py      model shell and CUDA graph                zerocopy.py      Gated DeltaNet mixer, fp16 decode state
int8_linear.py   int8 decode projections                   attention.py     decode attention over the KV cache
autotune.py      one-time configuration for the current GPU
"""
import autotune
from gdn_kernels import conv1d_prefill, conv1d_decode, gdn_decode, gated_rmsnorm   # noqa: F401
from gdn_prefill import gdn_prefill                                                # noqa: F401
from zerocopy import ZeroCopyMixin
from int8_linear import Int8Mixin
from attention import AttentionMixin
import backbone as _bb

autotune.tune_kernels()


class Backbone(AttentionMixin, Int8Mixin, ZeroCopyMixin, _bb.Backbone):
    pass
