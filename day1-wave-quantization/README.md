# Day 1: Wave quantization, Split-K and Stream-K

Code for *Wave Quantization in CUDA: Why Your GEMM Leaves 100 SMs Idle, and How Split-K and Stream-K in Triton Win Them Back*.

| File | Contents | Requirements |
|---|---|---|
| `waves.py` | Tiles, waves and SM efficiency for Llama-3-8B GEMM shapes on H100, A100, L4 and T4 | Python 3 |
| `streamk_sim.py` | Stream-K partitioning and fixup in NumPy, checked against `A @ B`, and a load-balance comparison of data-parallel, Split-K and Stream-K | NumPy |
| `streamk_triton.py` | Two-phase Stream-K matmul in Triton with a self-test | PyTorch, Triton |

## Usage

```bash
python waves.py
python streamk_sim.py
TRITON_INTERPRET=1 python streamk_triton.py   # CPU
python streamk_triton.py                      # GPU
```

`streamk_triton.py` prints `OK` or `FAIL` for each test shape.

## Verification

- `streamk_sim.py` matches a float64 reference to about 2e-7 relative error.
- `streamk_triton.py` passes its self-test in the Triton interpreter on four ragged shapes and compiles for sm_80 and sm_90.
- Efficiency figures come from the wave model in the article, not from profiler measurements.
