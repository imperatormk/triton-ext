"""A bfloat16 tile stored element by element keeps its values. The Metal
compiler loses a choice made between two `bfloat` registers and writes the
half bits of the value instead; a tile whose width divides N is stored by
vectors and never showed it."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="the dispatch path is torch's")

if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
    pytest.skip("needs an Apple GPU", allow_module_level=True)

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

M = 64


@triton.jit
def choose_and_store(x_ptr, y_ptr, out_ptr, M, N, R, FORM: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)[:, None]
    for off in range(0, N, BN):
        col = off + tl.arange(0, BN)[None, :]
        mask = (row < M) & (col < N)
        x = tl.load(x_ptr + row * N + col, mask=mask, other=0)
        if FORM == "zero":
            v = tl.where(row + 300 >= col, x, 0)
        elif FORM == "tiles":
            y = tl.load(y_ptr + row * N + col, mask=mask, other=0)
            v = tl.where(row + 300 >= col, x, y)
        elif FORM == "loop":
            v = x
            for i in range(0, R):
                v = tl.where(row + 300 + i >= col, v, 0)
        elif FORM == "branch":
            if R > 1:
                v = tl.where(row + 300 >= col, x, 0)
            else:
                v = x
        tl.store(out_ptr + row * N + col, v, mask=mask)


@triton.jit
def choose_and_store_whole(x_ptr, out_ptr, M, N, BM: tl.constexpr,
                           BN: tl.constexpr):
    """One mask for the whole tile; the columns past the last full tile stay."""
    pid = tl.program_id(0).to(tl.int64)
    row = pid * BM + tl.arange(0, BM)[:, None]
    x_ptr += row * N
    out_ptr += row * N
    for off in range(0, N // BN * BN, BN):
        col = off + tl.arange(0, BN)[None, :]
        v = tl.where(row + 300 >= col, tl.load(x_ptr + col), 0)
        tl.store(out_ptr + col, v, mask=pid < M)


def _tiles(N, dtype):
    # Small integers: exact in bfloat16 and in float16.
    x = torch.arange(M * N).reshape(M, N) % 120 + 1
    row, col = torch.arange(M)[:, None], torch.arange(N)[None, :]
    return x.to(dtype), (121 - x).to(dtype), row + 300 >= col


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=["bf16", "fp16"])
@pytest.mark.parametrize("N", [504, 512, 513, 528, 1025])
@pytest.mark.parametrize("form", ["zero", "tiles", "loop", "branch"])
@pytest.mark.parametrize("BM, BN, warps", [(16, 256, 1), (64, 512, 4)])
def test_masked_store_keeps_the_choice(form, N, dtype, BM, BN, warps):
    x, y, keep = _tiles(N, dtype)
    want = torch.where(keep, x, y if form == "tiles" else torch.zeros_like(x))
    out = torch.full_like(x, -1, device="mps")
    choose_and_store[(triton.cdiv(M, BM), )](x.to("mps"), y.to("mps"), out, M,
                                             N, 2, form, BM, BN, num_warps=warps)
    assert torch.equal(out.cpu(), want)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=["bf16", "fp16"])
@pytest.mark.parametrize("N", [504, 512, 513, 528, 1025])
@pytest.mark.parametrize("BM, BN, warps", [(16, 256, 1), (64, 512, 4)])
def test_whole_tile_mask_keeps_the_choice(N, dtype, BM, BN, warps):
    x, _, keep = _tiles(N, dtype)
    want = torch.where(keep, x, torch.zeros_like(x))
    want[:, N // BN * BN:] = -1
    out = torch.full_like(x, -1, device="mps")
    choose_and_store_whole[(triton.cdiv(M, BM), )](x.to("mps"), out, M, N, BM,
                                                   BN, num_warps=warps)
    assert torch.equal(out.cpu(), want)
