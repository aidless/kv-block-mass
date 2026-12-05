"""The bucketed atomic add must be masked to the real bucket count.

Why a runtime canary cannot see the bug: the out-of-range lanes hold p == 0 (they
are masked out), so an *unmasked* atomic writes `0.0` past the end of the mass
buffer — memory that happens to already be zero stays zero, which is why the
existing numeric tests pass either way. The address arithmetic, though, is plain:

    N = 600, kv_block_size = 16, BLOCK_N = 64
    num_blocks      = ceil(600 / 16)      = 38
    last tile lanes = 576 .. 639          -> bucket max = 639 // 16 = 39  (>= 38)

So the guard is two-part: (a) numeric equality on exactly that ragged shape, and
(b) a source-level lock that the atomic passes `mask=`, which fails loudly if the
mask is ever deleted. Documented as a pin rather than a behavioural test.
"""

import inspect
import re

import pytest
import torch

from tests.naive import block_mass_naive

cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA/ROCm device"
)

#: shape chosen so the last BLOCK_N tile reaches past N and past the last bucket
RAGGED_N = 600
RAGGED_BLOCK = 16
BLOCK_N = 64


def test_address_arithmetic_crosses_the_buffer_end():
    """Pure Python: the numbers above are what the source-level lock protects."""
    num_blocks = (RAGGED_N + RAGGED_BLOCK - 1) // RAGGED_BLOCK
    last_tile = list(range(RAGGED_N, RAGGED_N + BLOCK_N))   # the padded tail
    bucket_max = max(n // RAGGED_BLOCK for n in last_tile)
    assert bucket_max >= num_blocks, "if this fails the shape no longer exercises the bug"
    assert 639 // RAGGED_BLOCK == 39 and num_blocks == 38


def test_atomic_add_passes_a_mask():
    """Source lock: the atomic must be masked (see module docstring)."""
    tk = pytest.importorskip("kvblockmass.triton_kernel")
    kern = tk._block_mass_kernel
    src = inspect.getsource(getattr(kern, "fn", kern))  # JITFunction wraps .fn
    call = re.search(r"tl\.atomic_add\(.*?\)\n", src, flags=re.S)
    assert call is not None, "no tl.atomic_add found in the kernel"
    text = src[call.start():src.find(")\n", call.start()) + 2]
    assert "mask=" in text, (
        "tl.atomic_add is unmasked again: lanes past N address buckets past the "
        "mass buffer (N=600/block=16 -> bucket 39 vs 38 buffers)"
    )
    assert "bucket < n_buckets" in text, "mask must bound the bucket index"


@cuda
def test_ragged_shape_matches_naive():
    """The shape that exposed the bug must also stay numerically correct."""
    from kvblockmass.triton_kernel import block_mass_triton

    g = torch.Generator(device="cpu").manual_seed(5)
    q = torch.randn(1, 2, RAGGED_N, 16, generator=g).cuda()
    k = torch.randn(1, 2, RAGGED_N, 16, generator=g).cuda()

    got = block_mass_triton(q, k, causal=True, block_size=RAGGED_BLOCK, BLOCK_N=BLOCK_N)
    want = block_mass_naive(q, k, causal=True, block_size=RAGGED_BLOCK)
    assert got.shape == want.shape
    assert torch.allclose(got, want, rtol=2e-3, atol=1e-4), (
        f"max abs diff {(got - want).abs().max().item():.3e}"
    )
