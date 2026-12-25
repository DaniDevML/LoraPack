# Experiment: integer-only base model, bit-exact on GPU and CPU

Two parts: (1) an encoder/decoder that runs the network in integer arithmetic
only, so that a GPU and a CPU produce and read exactly the same bytes; (2) a much bigger base model, affordable because training runs on the GPU.

## Design

**Network** (`src/q8.rs`): the same kind of model as the MLP base, scaled up: 12 context bytes + 13 predictor bytes + 13
confidence buckets (16-d embeddings), two ReLU layers of **3072**, 256-way output + per-predictor logit biases. 12,160,664 parameters,
**12.2 MB** as int8 (`big_final.q8`, SHA-256 in `bench/results_q8/model_sha256.txt`).

**Integer inference, nothing in floating point:**

* weights int8 with a per-row scale, embeddings int8 with one shared scale, activations uint8 in [0, 127];
* products accumulate in int32 (layer 1 is a sum of int32 table rows, as in the MLP);
* requantisation between layers is `clamp((z * M + 2^29) >> 30, 0, 127)` with a per-row int32 multiplier M and int64 intermediates;
* the output logits are integers in units of 2^-5 nat; the softmax is an integer table of exp (768 entries, 24-bit), frequencies are
  `1 + w * (2^22 - 256) / sum(w)` in integer division, cumulative frequencies sum to at most 2^22;
* the escape (fixed-share mixture with an adaptive order-0 model, as on `dev`) is re-implemented in integers (weights in 2^-16, probabilities in 2^-24);
* the 13 history predictors were already integer code and are ported unchanged to the GPU;
* the range coder is the 64-bit carry-propagating coder of `dev` (the GPU keeps `low` as a 64-bit word plus a carry flag).

**Quantisation-aware training** (`tools/qat_train.py`): weights and activations are fake-quantised in the forward pass (per-row int8 weights,
activations clipped to [0, 8] and rounded to 7 bits), straight-through gradients, float master weights and Adam, scales refreshed every 20 steps.
The exported integer model reproduces the training simulation almost exactly: on a test model the integer engine measured 2.3881 bpb
against 2.3880 in the simulation.

**GPU kernels** (own Numba CUDA kernels, no cuBLAS; code and how to use it: `tools/q8_gpu.py` on the `legacy` branch, `LEGACY.md`): the predictors, layer-1 gathers, requantisation, logits, probabilities and the range coder.
The integer matrix products use an exact trick: int8 values are held in float32 and 16 products are accumulated in registers, flushed into
int32 every 512 terms so every partial sum stays below 2^24, where float32 is exact. The result is bit-identical to int32 accumulation.
The GPU codes many independent **blocks** in parallel (one per stream), since a single stream is sequential; the container (format mode 6) stores
the block lengths and payloads. A single block is the default on the CPU.

## Training

Single run, 33,001 s (9.2 h) of wall clock on the GTX 1060 6 GB, 435,649 steps of 512 positions (223 M byte-positions, about 1 epoch of the 220 MB
training corpus: enwik8 train, C4, CodeParrot), Adam, lr 1.5e-3 with cosine decay on elapsed time, checkpoints every 10 minutes (`--resume`).
The first 1.5 h shared the GPU with the GRU experiment (3.5k samples/s versus 6.8k alone). Final validation on a small subset:
1.709 bpb (simulation, without escape).

## Results

Bits per byte over each suite's test split (83 files in all three sets; round trip verified for all 84 files), shared model alone, with escape and CRC.
The int8 numbers are single block and without LoRA adapters (there is no adapter search for this model).

| suite | bytes | MLP base (dev) | GRU base | **int8 big, 3072** |
|---|---:|---:|---:|---:|
| enwik8 test split | 5,000,000 | 1.679 | **1.501** | 1.607 |
| web | 745,573 | 1.895 | 1.828 | **1.808** |
| python | 241,694 | 1.224 | 1.317 | **1.162** |
| canterbury | 2,810,784 | **2.542** | 2.546 | 2.553 |
| calgary | 2,628,406 | 2.591 | **2.574** | 2.614 |
| silesia (1 MB pieces) | 12,582,912 | **3.580** | 3.658 | 3.645 |
| all | 24,009,369 | **2.878** | 2.879 | 2.898 |

enwik8 test split in bytes: MLP 1,049,464, int8 big 1,004,183 (-4.3 %). Validation split (integer engine, no escape): enwik8 1.664, python 1.186, web 1.869, all 1.663
(MLP 1.7409). The 12 M-parameter model is clearly better than the 1.3 M MLP on text and code, and about equal on binary data and the
mixed suites. Independent blocks cost compression: on `enwik8_test_0`, 1 block 205,645 bytes (1.645 bpb), 256 blocks 222,850 (+8.4 %), 1024 blocks 238,832 (+16 %).

For scale, the same model after only 30 % of its training had reached 1.690 on enwik8: the extra training and the lower learning rate at the end were worth 0.08 bpb.
The training loss was still decreasing, so more time would help further.

## Speed

| | encode | decode |
|---|---:|---:|
| MLP base (dev), 1 core | 76.3 KB/s | 76.4 KB/s |
| GRU base, 1 core | 11.9 KB/s | 12.0 KB/s |
| int8 big, CPU, 1 core, 1 block (AVX2) | 24.4 KB/s | 24.7 KB/s |
| int8 big, CPU, 1 core, portable code path | | 19.8 KB/s |
| int8 big, CPU, 6 threads, 256 blocks | 104.4 KB/s | 106.9 KB/s |
| int8 big, CPU, 12 threads, 256 blocks | 143.2 KB/s | 140.0 KB/s |
| int8 big, **GPU** (GTX 1060), 256 blocks, 1 MB | **24.7 KB/s** | **24.6 KB/s** |
| int8 big, GPU, 1024 blocks | 26.2 KB/s | 26.1 KB/s |

On this machine the GPU (a 2016 mid-range card, no tensor cores or int8 instructions available through Numba) matches one CPU core and is
well below the 12-thread CPU; the GPU path is limited by the exact float32 matrix product (about 19 MFLOP per byte). It is not faster here, but it is
**the same bytes**: the point of the experiment is that the two devices are interchangeable. Speed is measured on 1 MB of enwik8: CPU rows are medians of three runs with nothing else running on the machine (`bench/results_speed/cpu.log`; the timings in `bench/results_q8/cpu_speed.log` and `crosscheck.tsv` were recorded while checking that outputs match, are much slower for reasons not established, and are not used), GPU rows one run on an otherwise idle card; on binary files the CPU engine is slower
because its activations are less sparse.

## Cross-device bit-exactness

`tools/q8_crosscheck.py` (on the `legacy` branch), results in `bench/results_q8/crosscheck.tsv`. For each of ten files (text, Python, binary, 3.7 KB to 1 MB, with 1 to 1024 blocks)
the file was encoded on the GPU and on the CPU, and the check is that

1. the GPU-encoded file is byte-identical to the CPU-encoded file;
2. the CPU decodes the GPU-encoded file to the original;
3. the CPU's portable code path (`LORAPACK_NO_AVX2=1`) does the same;
4. the GPU decodes the CPU-encoded file to the original.

All ten cases pass (0 mismatches). The 1 MB enwik8 file was also checked at 256 and 1024 blocks (CPU encode equals GPU encode; CPU decodes GPU output),
and the whole benchmark (84 files, 24 MB) round-trips on the CPU.

## Limits

* No LoRA adapter search for the int8 model: adapting an int8 network needs integer adapters, which was out of scope.
* GPU speed is not better than the CPU for this model on this card; the GPU needs many blocks to be efficient, which costs 8 % at 256 blocks.
* Larger blocks and a faster int8 matrix product (dp4a or tensor cores through CUDA C rather than Numba) are the obvious next steps for GPU speed.

## Reproducing

```
python tools/qat_train.py --train <data>/gpu/train --val <data>/gpu/valsub --out q8/big --h 3072 --lr 1.5e-3 --time-budget 33000
cargo build --release
target/release/lorapack compress in out --base q8/big.q8 [--blocks N --threads N]
target/release/lorapack decompress out in2 --base q8/big.q8 [--threads N]
target/release/lorapack eval <dir> --base q8/big.q8
python bench/q8_run.py <test-root> out.tsv --model q8/big.q8 --bin target/release/lorapack
python bench/compare_models.py "MLP=bench/results:lp_base" "int8=out.tsv:q8"
```

The GPU encoder/decoder and the cross-device check are kept on the `legacy` branch (`tools/q8_gpu.py`, `tools/q8_crosscheck.py`): they work and are bit-exact,
but gave no speed advantage on the card used. `LEGACY.md` there explains how to run, change and extend them.
