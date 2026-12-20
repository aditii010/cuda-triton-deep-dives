"""Two-phase Stream-K matmul in Triton.

Phase 1 runs a persistent grid. Each program owns an equal slice of the
flattened (tile, k-iteration) space, stores whole tiles to C and writes
partial tiles to a workspace (at most two per program).
Phase 2 sums the partials of each split tile in program order, so the
result is deterministic from run to run.

CPU test: TRITON_INTERPRET=1 python streamk_triton.py
"""
import torch
import triton
import triton.language as tl


@triton.jit
def streamk_phase1(A, B, C, WS, M, N, K,
                   s_am, s_ak, s_bk, s_bn, s_cm, s_cn,
                   iters_per_cta, total_iters,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    iters_per_tile = tl.cdiv(K, BK)
    tiles_n = tl.cdiv(N, BN)
    first_it = pid * iters_per_cta
    it = first_it
    it_end = tl.minimum(first_it + iters_per_cta, total_iters)
    while it < it_end:
        tile = it // iters_per_tile
        tile_start = tile * iters_per_tile
        tile_end = tile_start + iters_per_tile
        seg_end = tl.minimum(it_end, tile_end)
        rm = (tile // tiles_n) * BM + tl.arange(0, BM)
        rn = (tile % tiles_n) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_it in range(it - tile_start, seg_end - tile_start):
            rk = k_it * BK + tl.arange(0, BK)
            a = tl.load(A + rm[:, None] * s_am + rk[None, :] * s_ak,
                        mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
            b = tl.load(B + rk[:, None] * s_bk + rn[None, :] * s_bn,
                        mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
            acc += tl.dot(a, b)
        if (it == tile_start) & (seg_end == tile_end):
            tl.store(C + rm[:, None] * s_cm + rn[None, :] * s_cn,
                     acc.to(C.dtype.element_ty),
                     mask=(rm[:, None] < M) & (rn[None, :] < N))
        else:
            slot = tl.where(it == first_it, 0, 1)
            ws = WS + (pid * 2 + slot) * BM * BN \
                 + tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
            tl.store(ws, acc)
        it = seg_end


@triton.jit
def streamk_phase2(C, WS, M, N, s_cm, s_cn, iters_per_cta, iters_per_tile,
                   BM: tl.constexpr, BN: tl.constexpr):
    tile = tl.program_id(0)
    tiles_n = tl.cdiv(N, BN)
    tile_start = tile * iters_per_tile
    c_first = tile_start // iters_per_cta
    c_last = (tile_start + iters_per_tile - 1) // iters_per_cta
    if c_first != c_last:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        offs = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
        for c in range(c_first, c_last + 1):
            # slot 0: the piece at the start of program c's range, slot 1: the piece at its end
            slot = tl.where((c * iters_per_cta) // iters_per_tile == tile, 0, 1)
            acc += tl.load(WS + (c * 2 + slot) * BM * BN + offs)
        rm = (tile // tiles_n) * BM + tl.arange(0, BM)
        rn = (tile % tiles_n) * BN + tl.arange(0, BN)
        tl.store(C + rm[:, None] * s_cm + rn[None, :] * s_cn, acc.to(C.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))


def streamk_matmul(a, b, num_ctas, BM=64, BN=64, BK=32):
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    tiles = triton.cdiv(M, BM) * triton.cdiv(N, BN)
    iters_per_tile = triton.cdiv(K, BK)
    total = tiles * iters_per_tile
    iters_per_cta = triton.cdiv(total, num_ctas)
    ws = torch.empty((num_ctas * 2, BM, BN), device=a.device, dtype=torch.float32)
    streamk_phase1[(num_ctas,)](a, b, c, ws, M, N, K,
                                a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                c.stride(0), c.stride(1), iters_per_cta, total,
                                BM=BM, BN=BN, BK=BK)
    streamk_phase2[(tiles,)](c, ws, M, N, c.stride(0), c.stride(1),
                             iters_per_cta, iters_per_tile, BM=BM, BN=BN)
    return c


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    for (M, N, K, P) in [(256, 512, 640, 7), (200, 300, 1000, 13), (128, 128, 4096, 33), (64, 64, 64, 5)]:
        a = torch.randn(M, K, device=dev)
        b = torch.randn(K, N, device=dev)
        c = streamk_matmul(a, b, P)
        ref = (a.double() @ b.double()).float()
        err = ((c - ref).abs().max() / ref.abs().max()).item()
        print(f"M={M} N={N} K={K} programs={P}: max rel err {err:.1e}", "OK" if err < 1e-5 else "FAIL")
