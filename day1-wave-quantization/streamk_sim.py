"""Stream-K GEMM simulated with NumPy.

Each CTA gets an equal, contiguous range of MAC-loop iterations over the
flattened (tile, k-iteration) space. Tiles split across CTAs are combined in
a fixed order. The script checks the result against A @ B and compares the
load balance of data-parallel, Split-K and Stream-K schedules.
"""
from math import ceil

import numpy as np


def streamk_gemm(A, B, BM, BN, BK, P):
    M, K = A.shape
    N = B.shape[1]
    tiles_n = ceil(N / BN)
    tiles = ceil(M / BM) * tiles_n
    iters_per_tile = ceil(K / BK)
    total = tiles * iters_per_tile
    iters_per_cta = ceil(total / P)

    C = np.zeros((M, N), np.float32)
    partials = {}
    for cta in range(P):
        it, end = cta * iters_per_cta, min((cta + 1) * iters_per_cta, total)
        while it < end:
            tile = it // iters_per_tile
            tile_start, tile_end = tile * iters_per_tile, (tile + 1) * iters_per_tile
            seg_end = min(end, tile_end)
            m0, n0 = (tile // tiles_n) * BM, (tile % tiles_n) * BN
            acc = np.zeros((min(BM, M - m0), min(BN, N - n0)), np.float32)
            for k_it in range(it - tile_start, seg_end - tile_start):
                k0 = k_it * BK
                acc += A[m0:m0 + BM, k0:k0 + BK] @ B[k0:k0 + BK, n0:n0 + BN]
            if it == tile_start and seg_end == tile_end:
                C[m0:m0 + BM, n0:n0 + BN] = acc
            else:
                partials[(tile, cta)] = acc
            it = seg_end

    split_tiles = sorted({t for t, _ in partials})
    for tile in split_tiles:
        ctas = sorted(c for t, c in partials if t == tile)
        m0, n0 = (tile // tiles_n) * BM, (tile % tiles_n) * BN
        acc = partials[(tile, ctas[0])].copy()
        for c in ctas[1:]:
            acc += partials[(tile, c)]
        C[m0:m0 + BM, n0:n0 + BN] = acc

    stats = dict(tiles=tiles, iters_per_cta=iters_per_cta, split_tiles=len(split_tiles))
    return C, stats


def makespan(M, N, K, BM, BN, BK, P, mode, split=1):
    """MAC iterations run by the busiest CTA, and the total iteration count."""
    tiles = ceil(M / BM) * ceil(N / BN)
    iters_per_tile = ceil(K / BK)
    total = tiles * iters_per_tile
    if mode == "dp":
        return ceil(tiles / P) * iters_per_tile, total
    if mode == "splitk":
        return ceil(tiles * split / P) * ceil(iters_per_tile / split), total
    if mode == "streamk":
        return ceil(total / P), total
    raise ValueError(f"unknown mode: {mode}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for M, N, K, P in [(256, 512, 640, 7), (200, 300, 1000, 13), (128, 128, 4096, 132)]:
        A = rng.standard_normal((M, K), dtype=np.float32)
        B = rng.standard_normal((K, N), dtype=np.float32)
        C, s = streamk_gemm(A, B, 64, 64, 32, P)
        ref = A.astype(np.float64) @ B.astype(np.float64)
        err = np.abs(C - ref).max() / np.abs(ref).max()
        print(f"{M}x{N}x{K}, {P} CTAs: {s['tiles']} tiles, {s['iters_per_cta']} iterations per CTA, "
              f"{s['split_tiles']} split tiles, max rel err {err:.1e}")

    print("\nBusiest CTA in MAC iterations (SM efficiency), H100 132 CTAs, 128x256 tiles, BK=64")
    for M, N, K in [(256, 4096, 4096), (1024, 4096, 4096), (2176, 1920, 4096)]:
        cells = []
        for name, mode, split in [("DP", "dp", 1), ("Split-K 4", "splitk", 4), ("Stream-K", "streamk", 1)]:
            ms, total = makespan(M, N, K, 128, 256, 64, 132, mode, split)
            cells.append(f"{name} {ms} ({total / (132 * ms):.0%})")
        print(f"  {M}x{N}x{K}: " + " | ".join(cells))
