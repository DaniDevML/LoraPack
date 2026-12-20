# Lorapack

**Lossless file compression with a shared neural base model and per-file LoRA adapters, written in Rust.**

Lorapack explores one idea: two parties share a general-purpose neural compression model (the *base model*).
To send a file, the sender briefly **overfits low-rank (LoRA) adapters to that exact file**, then ships the
adapter weights plus the arithmetic-coded data. The receiver loads the same base model, applies the adapters,
and decodes the file bit-for-bit.

```
 sender                                                     receiver
 ──────                                                     ────────
 file ──► overfit LoRA adapters on the file                 shared base model
          (base model frozen)                                       │
              │                                                     ▼
              ├─► quantize + entropy-code adapters ──┐      load adapters into base
              │                                      ├────► decode payload ──► identical file
              └─► arithmetic-code file with the ─────┘
                  overfit model  (payload)
```

Lossless reconstruction is guaranteed by the arithmetic coder, not by model accuracy. A better-fitting model only
makes the payload smaller. The sender therefore tries several adapter configurations, **and the plain base model
with no adapters**, and keeps whichever output is smallest. If nothing beats the raw bytes, the file is stored raw.

## Results

Held-out benchmark: 19 text-like files (761 KB total), none in the training data. Sizes in bytes; lower is better.
Every Lorapack output was decompressed and compared byte-for-byte (0 failures).

| Compressor | Total size | vs. gzip -9 |
|---|---:|---:|
| gzip -9 | 168,363 | – |
| bzip2 -9 | 157,247 | −6.6% |
| xz -9e | 156,492 | −7.0% |
| zstd -19 --ultra | 156,799 | −6.9% |
| zstd -19 + 473 KB dictionary trained on the same corpus | 141,975 | −15.7% |
| **Lorapack, base model only** | **124,895** | **−25.8%** |
| **Lorapack, base model + per-file LoRA** | **122,051** | **−27.5%** |

On a single 778 KB minified-JavaScript file: gzip 155,508, xz 120,844, zstd+dict 121,358,
Lorapack 100,348 (base only) and **96,179** (with LoRA).

Lorapack is smallest on 18 of 19 files. **It loses on one**, a Czech-language text file in a legacy code page
that the base model has barely seen (9,015 bytes vs. 8,419 for bzip2). Full per-file numbers and raw outputs are in
[`bench/results/`](bench/results).

### Read this before quoting the numbers

- **The base model is not free.** The 2.2 MB base model is a shared prior that both sides must already have, and its
  size is not counted above. gzip/xz have no such prior. The zstd+dictionary row is the fairer comparison, and even
  that dictionary is smaller (473 KB) than the base model (2.2 MB).
- **The per-file LoRA step adds only 2.3% overall.** About 80% of that gain comes from the one out-of-distribution
  file; excluding it, adapters save 0.5%. Most of the compression comes from the base model and its adaptive
  predictors. LoRA pays off mainly for large or unusual files.
- **Speed.** Decoding runs at roughly 80–100 KB/s on one core of an Intel i7-8700, orders of magnitude slower than gzip.
  Compressing with the LoRA search took 15–57 s per file here; base-only compression takes about as long as decoding.
- **Test files are not shared.** They were drawn from software installed on the author's machine and cannot be
  redistributed, so the exact numbers can't be reproduced bit-for-bit by others. The scripts work on any directory.
- Not compared against context-mixing compressors (paq8, cmix) or NNCP, which are expected to be strong.
- Design choices were made while looking at this same 19-file set (there is no separate validation set), so the
  results are likely somewhat optimistic.

The accompanying paper discusses these points in detail: [`paper/paper.pdf`](paper/paper.pdf).

## How it works

- **Model.** A byte-level predictor: a small MLP (2 hidden layers of 384 units, 543k parameters) over the previous
  12 bytes plus the outputs of 13 *adaptive predictors*. Those learn from the data as it is coded and cost no side
  information: hashed order-1 to order-12 contexts (orders 1, 2, 3, 4, 5, 6, 8, 12), current-word and previous-word contexts, a sparse context, a
  column/line-above context, and a long-range match model.
- **LoRA.** Rank-r adapters on the first, second and output layers. The base stays frozen; only the adapters are
  trained, with Adam, on the file itself.
- **Adapter cost.** Adapters are quantized (4–6 bits per weight), arithmetic-coded, and stored in the file, so the
  encoder only uses them when they pay for themselves.
- **Coding.** 64-bit range coder driven by the model's probabilities, with a floor on every symbol's probability so
  any byte stays encodable.
- **Determinism.** Encoder and decoder must compute identical floating-point results. The code uses fixed
  summation orders, its own `exp`, no fast-math, and no threading in the decoder. This has been tested on one
  machine only; cross-machine decoding is untested.
- **Speed.** Layer 1 is a table lookup, layers 2 and 3 skip zero activations, and matrix kernels use AVX2 when
  available. Training and the adapter search are multi-threaded.

## Quick start

Requires a Rust toolchain.

```bash
cargo build --release
cargo test --release            # gradient checks, coder and end-to-end round-trip tests
```

**1. Train a base model** on a corpus of files (or point it at directories, or give `--list paths.txt`):

```bash
./target/release/lorapack train-base path/to/corpus --out base.ncb \
    --k 12 --d 16 --h 384 --steps 20000 --batch 512 --max-bytes 46000000
```

The benchmark above used this configuration on 1,802 files (46 MB: Python, JavaScript, C/C++ headers, XML, HTML,
Perl, Markdown, JSON, CSS, CSV and similar); it took about 10 minutes on a 12-thread CPU.

**2. Compress** (the sender), searching adapter ranks/layers/bit-widths and keeping the smallest result:

```bash
./target/release/lorapack compress input.txt input.ncz --base base.ncb \
    --ranks 0,1,2 --masks 4,7 --qbits 4,5,6 --epochs 15
```

`--ranks 0` skips adapters entirely (fast). `--masks` is a bitmask of adapted layers (1 = first, 2 = second, 4 = output).

**3. Decompress** (the receiver, with the same `base.ncb`):

```bash
./target/release/lorapack decompress input.ncz output.txt --base base.ncb
```

A fingerprint of the base model is stored in every file; decoding with a different base is rejected.

**Reproduce the benchmark** on your own files:

```bash
bench/bench.sh base.ncb path/to/test-dir [zstd.dict] -- --ranks 0,1,2 --masks 4,7 --qbits 4,5,6 --epochs 15
```

It compares against gzip, bzip2, xz and zstd (and a zstd dictionary if you pass one) and verifies every round trip.

## Repository layout

| Path | Contents |
|---|---|
| `src/model.rs` | Network, LoRA, forward and hand-written backward pass |
| `src/pred.rs` | Adaptive predictors (order-N, word, sparse, column, match) |
| `src/rc.rs` | Range coder and adaptive model for adapter weights |
| `src/codec.rs` | File format, adapter quantization, encode/decode, candidate search |
| `src/train.rs` | Multi-threaded Adam training for the base model and the adapters |
| `src/math.rs` | Deterministic numeric kernels |
| `bench/` | Benchmark script and the raw results behind the table above |
| `paper/` | The paper: `paper.pdf`, built from `paper.tex` (IEEE two-column LaTeX) by `build_pdf.ps1` |

## Limitations and status

This is a research prototype.

- Both parties must hold a bit-identical base model; there is no model distribution mechanism.
- Decoding is slow and sequential by nature of the method.
- Only byte-level, text-like data has been evaluated. Binary formats and already-compressed data have not.
- The shipped base model is **not** included in the repository (it was trained on files from a private machine).
  Train your own with step 1.

## License

Copyright (C) 2026 Daniel Rotkopf.

Lorapack is free software, released under the [GNU General Public License v3.0 or later](LICENSE). You can
redistribute it and/or modify it under the terms of that license. It is distributed in the hope that it will be
useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR
PURPOSE.

## Author

Daniel Rotkopf
