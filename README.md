# vla-kernels

Hand-written, Blackwell-tuned **CUDA/Triton kernels** for the hottest ops of a
**vision-language-action (VLA)** policy, with a reproducible profiling toolkit
that measures every speedup and checks that the actions still match the original
model's. Built and run on **NVIDIA Jetson Thor**.

> Take a public VLA (**SmolVLA**), hand-write fused kernels for its hot ops, and
> measure how much faster the whole model runs on Thor, with an accuracy check on
> every step.

## Why

GPU kernel craft (coalescing, warp/block reductions, online softmax, tensor-core
GEMM) shown on a *real* workload, with **speed _and_ accuracy** measured end to end
rather than microbenchmarks alone.

## Status

| component | state |
|-----------|-------|
| Kernel #1 — fused softmax (v0–v3 + auto) | ✅ built, tested, benchmarked → [docs/softmax.md](docs/softmax.md) |
| Library baselines — cuDNN softmax, CUB-reduction softmax | ✅ benchmarked + profiled alongside ours |
| Nsight Compute roofline analysis (all 6 kernels) | ✅ → [docs/softmax.md](docs/softmax.md) |
| Bench toolkit (correctness/latency/bandwidth, ncu parser, trtexec) | ✅ |
| SmolVLA harness (load / patch / parity / e2e / LoadGen) | ✅ measured on Thor |
| Variant comparison: eager · kernel-patch · torch.compile · +CUDA Graphs | ✅ → [results/e2e_comparison.md](results/e2e_comparison.md) |
| Kernel #2 — fused attention v3/v4/v4s (GQA-native, analytic mask; v4 = CUTLASS/CuTe register pipeline, v4s = swizzled dense smem, ships as default) | ✅ about 1.2× faster per call than PyTorch's memory-efficient kernel in the compiled model; 0.5-2.1 ms end to end, accuracy check PASS → [docs/attention.md](docs/attention.md) |
| WMMA GEMM · Triton ports · INT8/TRT · C++ deployment | ⏳ roadmap |

## Results

Measured 2026-12-03 on Jetson Thor: MAXN, GPU clock locked at 1575 MHz, torch
2.11.0+cu130, lerobot 0.6.0. Each step ran 300 timed calls in two rounds, the
second in reverse order. **5.5× faster end to end (198.3 → 36.0 ms in round 2; 5.2×
in round 1), and every step passes the accuracy check.**

| step | change | p50 ms, round 1 / 2 | cosine | worst joint |
|---|---|---|---|---|
| 0 | plain PyTorch | 192.9 / 198.3 | reference | reference |
| 1 | `torch.compile` + CUDA Graphs | 69.3 / 68.0 | 0.99997 | 0.048 |
| 2 | flash-first SDPA + eager attention routed to SDPA | 51.9 / 51.7 | 0.99995 | 0.068 |
| 3 | fused attention kernel v4 at the 160 expert sites | 51.3 / 49.6 | 0.99995 | 0.064 |
| 4 | modules left in fp32 cast to bf16 | 44.8 / 43.2 | 0.99995 | 0.059 |
| 5 | language padding removed (prefix 241 → 197) | 42.7 / 42.6 | 0.99994 | 0.082 |
| 6 | one graph (8 graph breaks → 0) | 40.1 / 39.2 | 0.99996 | 0.059 |
| 7 | timestep embedding in fp32, v4s kernel (`compiled-vk7s`, default) | **37.3 / 36.0** | 0.99997 | 0.064 |

LoadGen SingleStream on `compiled-vk7s`: VALID, p90 36.13 ms.

**The accuracy check** compares action chunks with plain PyTorch's on 16 seeded
synthetic inputs. The bars are mean cosine ≥ 0.99 and worst joint ≤ 0.12 (largest
difference ÷ that joint's standard deviation, `--joint-tol 0.12`). It measures
numerical agreement. Task success has not been measured: no simulation or robot
rollouts have been run.

- **Where the time went:** compile and CUDA Graphs saved 80% of the total (round
  2), attention routing 10%, fixes found by profiling 9%, and the hand-written
  attention kernel about 1%.
- **Attention kernel:** in the compiled model, v4 takes 14.5 µs per
  cross-attention call and about 17.5 µs per self-attention call. PyTorch's
  memory-efficient kernel takes 17.8 and 21.5 µs on the same shapes. The model's
  GPU time drops by about 3 ms, mostly because 90 preparation launches go away.
  → [docs/attention.md](docs/attention.md)
- **Softmax kernel:** v4 is up to about 3× faster than `torch.softmax` (2.9× in
  bf16), and ahead of cuDNN and CUB on rows of 4,096 or more. On narrow rows the
  libraries are as fast or faster; cuDNN wins at 128 columns.
  → [docs/softmax.md](docs/softmax.md)
- **A faster kernel is not a faster model:** swapping only the softmax into plain
  PyTorch gave no gain (−0.6% and +5.5% in two rounds). Fusing the whole
  attention chain is what paid.
- **Graph breaks:** all came from one boolean-mask assignment in the vision
  embeddings, which does nothing when the cameras are fixed.
- **fp64 timestep:** lerobot computes the embedding in float64 on CUDA. In fp32,
  53 of 7,200 embedding values differ by one bf16 step, and the action chunks
  are unchanged within the accuracy check.
- **TensorRT 10.13:** a bf16 engine of the stock model with CUDA Graphs runs in
  33.1 ms, about 8% faster than ours in the same session (35.8-36.2 ms), but it
  fails the accuracy check with a worst joint of 0.224. `compiled-vk7s` is the
  fastest version measured here that passes.

**Corrected in December 2026.** An earlier README gave numbers from single July
runs. The re-measurement changed these: softmax "up to 3.5×" (now 2.9× in bf16),
an accuracy bar of 0.99995 (the bar in the code is 0.99), "11 breaks" (that was
the number of graphs), "ahead of TensorRT" (that run had CUDA Graphs off), and
fp32 timesteps "bit-identical" after the bf16 cast (they are not). The July
record stays in [results/e2e_comparison.md](results/e2e_comparison.md).

## Layout

```
kernels/   hand-written CUDA (softmax done; layernorm/attention/gemm next) + common utils
triton/    Triton equivalents (CUDA-vs-Triton-vs-cuBLAS comparison) — roadmap
bench/     op-agnostic kernel bench, roofline classifier, trtexec parser, 3-tier driver, rig.sh
vla/       SmolVLA load + kernel patch + accuracy parity + end-to-end latency
tests/     pytest correctness (kernel == torch reference)
docs/      per-kernel optimization writeups
```

## Quickstart

Kernels build on the host toolchain (CUDA 13 / nvcc + ninja); the VLA/ML env
lives in Docker.

```bash
# kernels (host)
python3 -m pytest tests/test_softmax.py -q
python3 bench/bench_kernel.py --op softmax --dtypes fp32,fp16 --out results/softmax.csv

# determinism for clean numbers
bash bench/rig.sh

# VLA original-vs-tuned (Docker)
docker build -t vla-kernels .
docker run --rm -it --runtime nvidia -v "$PWD":/work vla-kernels \
    python3 vla/eval_accuracy.py --variant tuned --baseline results/acc_original.json
```

## Environment

Jetson Thor (sm_110, Blackwell) · CUDA 13.0 / nvcc · PyTorch 2.12+cu130 ·
Triton 3.7 · TensorRT (`trtexec`) · Nsight Systems/Compute. SmolVLA via
`lerobot` (`lerobot/smolvla_base`) in Docker.

## Roadmap

1. LayerNorm (Welford online) → 2. Fused flash-style attention (reuses online
softmax; biggest e2e win) → 3. Tiled → tensor-core (WMMA) GEMM vs cuBLAS →
4. Triton ports + comparison table → 5. TensorRT + INT8 path (stresses
accuracy parity) → 6. Cumulative end-to-end SmolVLA headline on Thor.

## License

[Apache License 2.0](LICENSE). The `third_party/cutlass` submodule is NVIDIA's
CUTLASS, under its own BSD-3-Clause license.
