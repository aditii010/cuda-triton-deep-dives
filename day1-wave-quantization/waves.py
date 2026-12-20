"""Tiles, waves and SM efficiency for Llama-3-8B GEMM shapes.

Assumes one resident CTA per SM, which is how large-tile Hopper GEMMs
(128x128 and 128x256, warp-specialized) run.
"""
from math import ceil

GPUS = {"H100 SXM": 132, "A100": 108, "L4": 58, "T4": 40}

# (N, K) per projection: hidden size 4096, 8 KV heads of 128, FFN 14336.
LAYERS = {
    "QKV (fused)": (6144, 4096),
    "O proj": (4096, 4096),
    "gate+up (fused)": (28672, 4096),
    "down proj": (4096, 14336),
}


def wave_stats(M, N, BM, BN, sms):
    tiles = ceil(M / BM) * ceil(N / BN)
    waves = ceil(tiles / sms)
    efficiency = tiles / (waves * sms)
    last_wave = tiles - (waves - 1) * sms
    return tiles, waves, efficiency, last_wave


if __name__ == "__main__":
    sms = GPUS["H100 SXM"]
    for BM, BN in [(128, 128), (128, 256)]:
        print(f"\nH100 SXM, {sms} SMs, {BM}x{BN} tiles")
        print(f"{'layer':16s} {'M':>5s} {'tiles':>6s} {'waves':>5s} {'last':>5s} {'eff':>6s}")
        for name, (N, K) in LAYERS.items():
            for M in [64, 256, 1024, 4096]:
                tiles, waves, eff, last = wave_stats(M, N, BM, BN, sms)
                print(f"{name:16s} {M:5d} {tiles:6d} {waves:5d} {last:5d} {eff:6.1%}")

    print("\nOne tile past a full wave:")
    for tiles in [132, 133, 264, 265]:
        waves = ceil(tiles / sms)
        print(f"  {tiles} tiles -> {waves} waves, efficiency {tiles / (waves * sms):.1%}")

    print("\nO proj, M=1024, 128x128 tiles, across GPUs:")
    for gpu, n_sms in GPUS.items():
        tiles, waves, eff, _ = wave_stats(1024, 4096, 128, 128, n_sms)
        print(f"  {gpu:9s} {n_sms:4d} SMs: {tiles} tiles, {waves} waves, efficiency {eff:.1%}")
