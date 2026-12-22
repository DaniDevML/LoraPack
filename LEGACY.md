# Legacy branch: code that was tried, works, and did not earn a place in `dev`

`dev` keeps what pays for itself. This branch keeps everything else from the experiments, with enough instructions to rebuild it, change it
and build on it. It is a full snapshot of the tree at the merge of the experiments (so it builds and runs on its own) plus this file.
Nothing here is maintained; if you improve something, open a branch from `legacy` and say what you measured.

| piece | where | status |
|---|---|---|
| GPU encoder/decoder for the int8 model | `tools/q8_gpu.py` | works, bit-exact with the Rust CPU engine, but no faster than one CPU core on a GTX 1060 |
| cross-device bit-exactness harness | `tools/q8_crosscheck.py` | works (needs the GPU coder) |

Everything the experiments produced that *is* useful lives on `dev`: the GRU base (`src/gru.rs`, `tools/gpu_train_gru.py`,
`docs/recurrent-base.md`), the integer base model and its CPU engine (`src/q8.rs`), the quantisation-aware trainer
(`tools/qat_train.py`, `tools/fast_gemm.py`) and the benchmark scripts (`bench/q8_run.py`, `bench/compare_models.py`, `docs/int8-gpu.md`).
Section 3 shows how to reproduce those too.

## 1. The GPU coder (`tools/q8_gpu.py`)

### What it is

A complete encoder and decoder for the int8 model (file format NCQ1, container mode 6 of `src/q8.rs`) written as Numba CUDA kernels.
Nothing on the coding path is floating point except one trick that is exact (below), and no cuBLAS is used, so any CUDA device produces
the same bytes as the CPU. A file written by the GPU decodes with `lorapack decompress` and the other way round.

Per time step, for all S blocks in parallel (one GPU thread or one matrix row per block):

1. `k_prep` (encode) / `k_predict_step` (decode): the 13 adaptive history predictors (port of `src/pred.rs`, integer hashes and counters) produce the features;
2. `k_layer1`: layer 1 as a sum of 38 int32 table rows (the first layer is a table lookup, as on the CPU), requantised to [0,127];
3. `gemm_nt_exact`: `H1 (S x h) . W2^T` as float32 FMAs on integer values. Products of int8 x [0,127] are below 2^14, 512 of them stay below 2^24, so every
   partial sum is an exact float32 integer; sums are flushed to int32 every 512 terms. This is bit-identical to int32 accumulation;
4. `k_requant_hidden`, `gemm_nt_exact` for the output layer, `k_logits` and `k_bias`: integer requantisation, integer logits (units of 2^-5 nat) plus predictor biases;
5. `k_encode` / `k_decode`: integer exp table -> frequencies -> integer escape mixture with an order-0 model -> 64-bit range coder
   (`low` as a 64-bit word plus a carry flag, the carry-propagating coder of `src/rc.rs`); `k_update_step` updates the predictors;
6. the host runs one such step per time step (`encode_blocks` / `decode_blocks`), then finishes each stream (`host_finish`) and packs the container.

The model must match the Rust engine in every constant: `SHIFT=30, FRAC=5, EXPN=768, EXPBITS=24`, `TOT = 2^22`, escape constants. The model fingerprint
(FNV over the tensors) is computed in both languages and stored in the container; a mismatch is rejected.

### How to run it

Requirements: Python 3 with `numpy` and `numba`, a CUDA toolkit and a CUDA GPU (developed on a GTX 1060 6 GB, compute capability 6.1).

```
cargo build --release
# a model: train one (section 3) or use any NCQ1 file
python tools/q8_gpu.py compress   in.bin   out.ncz --model m.q8 --blocks 256
python tools/q8_gpu.py decompress out.ncz  back.bin --model m.q8
target/release/lorapack decompress out.ncz back2.bin --base m.q8     # the CPU reads the GPU's file
target/release/lorapack compress   in.bin  cpu.ncz --base m.q8 --blocks 256 --threads 12 ; cmp cpu.ncz out.ncz   # identical bytes
```

The number of blocks is the GPU's batch size: with S blocks the matrix products are S x h x h. Few blocks leave the GPU idle (a single block is 0.1 KB/s),
many blocks cost compression (independent predictors and no shared history): measured on 1 MB of enwik8, 1 block 1.645 bpb, 256 blocks 1.783 (+8.4 %), 1024 blocks 1.911 (+16 %).

Cross-device check, the way it was run for the report:

```
python tools/q8_crosscheck.py --model m.q8 --bin target/release/lorapack --out crosscheck.tsv --tmp /some/tmp  file1:1 file2:16 file3:512 ...
```

For each `file:blocks` it encodes on the GPU and the CPU, requires identical bytes, and decodes each file's output on the other device (and on the CPU's
non-AVX2 path). It exits non-zero on any mismatch. Results of the run in the report: `bench/results_q8/crosscheck.tsv` (10 files, 0 mismatches).

### Measured (GTX 1060 6 GB, final 12 M-parameter model, 1 MB of enwik8, machine otherwise idle)

| | encode | decode |
|---|---:|---:|
| GPU, 256 blocks | 24.7 KB/s | 24.6 KB/s |
| GPU, 1024 blocks | 26.2 KB/s | 26.1 KB/s |
| CPU, 1 core (AVX2) | 24.6 KB/s | 24.0 KB/s |
| CPU, 12 threads, 256 blocks | 149 KB/s | 149 KB/s |

Why it is not faster: the work per byte is about 19 MFLOP; the exact float32 product reaches only a fraction of the card's 4.4 TFLOP/s, the card has
no usable int8 path from Numba, and the CPU engine skips zero activations (roughly 60 % of the hidden activations are zero, e.g. 766 of 2048 non-zero in one measured step of a small model) while the GPU computes them.
Throughput stops growing between 256 and 1024 blocks, so it is compute bound, not launch bound (it was launch bound until the per-step host copies were removed: 59 s -> 13 s on a 16 KB test).

### Ideas, in the order I would try them

1. **int8 tensor-core / `dp4a` products** written in CUDA C (via `cupy.RawKernel`, NVRTC or a small `.cu`): 4x the throughput of float32 FMAs on cards that have it, and still exact (int32 accumulation).
   Numba does not expose `dp4a`; this is the biggest lever.
2. Sparse activations: gather the non-zero columns of H1/H2 (most entries are zero) before the product.
3. Capture one time step as a CUDA graph (or write one persistent kernel) to remove the ~10 launches per step; it matters when S is small.
4. Share the layer-1 tables and weights between devices of a multi-GPU box; code different files on different devices.
5. Predictors on the GPU are one thread per stream and serial; for long blocks they become the critical path once the products get fast.
6. Make blocks cheaper: let blocks start from the final state of a shared pre-pass over earlier text instead of from scratch (needs a format change).

## 2. Changing the model and keeping the two engines in step

* Sizes: `--h` and `--k` of `tools/qat_train.py`; the Rust and Python engines read the sizes from the NCQ1 header, nothing is hard-coded except the constants above.
* If you change a constant (`SHIFT`, `FRAC`, `EXPN`, the probability total), change it in `src/q8.rs`, `tools/qat_train.py` (`export_q8`) and `tools/q8_gpu.py`, rebuild, and run the cross-check. `cargo test --release q8` checks the CPU engine against itself (round trips, valid frequencies).
* If you change the predictors (`src/pred.rs`), the GPU port (`predict_one`, `update_one`) must change identically; `export-feats` output vs the GPU features is the quickest check (it was compared row by row once and matched exactly).
* There is no floating point anywhere on the coding path of the CPU engine; keep it that way, otherwise bit-exactness across CPUs and GPUs is lost.

## 3. Reproducing everything from scratch

Data: the public sets of the paper (`bench/prepare_data.py`, manifest `bench/data_manifest.json`). Features for the GPU trainers:

```
target/release/lorapack export-feats <data>/train --out <data>/gpu/train
target/release/lorapack export-feats <data>/val   --out <data>/gpu/val
```

* **GRU base** (about 2 h on a GTX 1060):
  `python tools/gpu_train_gru.py --train <data>/gpu/train --val <data>/gpu/valsub --out gru.ncg --h 432 --steps 14000 --batch 128 --T 64 --lr 3e-3`
  then `target/release/lorapack eval|compress|decompress ... --base gru.ncg`. Details and results: `docs/recurrent-base.md`.
* **int8 base**, the run of the report (9.2 h):
  `python tools/qat_train.py --train <data>/gpu/train --val <data>/gpu/valsub --out q8/big --h 3072 --lr 1.5e-3 --time-budget 33000 --ckpt-every 600 --eval-every 3600`
  (writes `big.q8` and a resumable `big.npz` every 10 minutes; add `--resume` to continue). Details and results: `docs/int8-gpu.md`.
* **Benchmarks**: `python bench/q8_run.py <test-root> out.tsv --model big.q8 --bin target/release/lorapack` and `python bench/compare_models.py "label=file.tsv:column" ...`;
  the MLP/GRU runs use `bench/bench.sh` as before.
* The models themselves are not in the repository (5.3 MB GRU, 12.2 MB int8); the SHA-256 of the ones used in the report are in `bench/results_gru/model_sha256.txt` and `bench/results_q8/model_sha256.txt`.

## 4. Other things learned on the way (negative or neutral results)

* The simple tiled GEMMs of `tools/gpu_train.py` are 2-6x slower than the register-blocked ones of `tools/fast_gemm.py` (383 vs 68 GFLOP/s for the A.B^T product on a GTX 1060).
  `gpu_train.py` and `gpu_train_gru.py` still use the simple kernels; switching them is a drop-in change (results identical in the tests) and would speed up training of the MLP and GRU.
* Builtin two-argument `min`/`max` fail to compile inside Numba CUDA kernels here ("Signature mismatch"); use conditional expressions.
* A pure-integer escape (fixed-share mixture with an order-0 model) is needed on binary data: without it a mid-training int8 checkpoint coded Canterbury at 5.49 bpb instead of 2.57.
* Training the int8 model on a GPU that is shared with another job halves the throughput but, with a wall-clock budget, does not change when it ends; it only reduces the number of steps.
* Independent blocks are the price of GPU parallelism: see the block table above.
