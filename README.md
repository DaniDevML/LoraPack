# Lorapack

**Lossless file compression with a shared neural base model and per-file LoRA adapters, written in Rust.**

Lorapack explores one idea: two parties share a general-purpose neural compression model (the *base model*).
To send a file, the sender may briefly **overfit low-rank (LoRA) adapters to that exact file**, then ships the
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

Everything below uses **public data only**, fixed train / validation / test splits, and a test set evaluated **once**,
after the model and the search settings were frozen on the validation split. The base model (1.3 M parameters,
5.3 MB) was trained on 220 MB of Wikipedia (enwik8), web text (C4) and Python (CodeParrot). All 84 test files
were decompressed and compared byte-for-byte (0 failures). Sizes in bytes, lower is better; "zstd+D" is zstd
with a 2.17 MB dictionary trained on the *same* training data.

| Test suite | Raw | xz -9e | Brotli | zstd+D | **Lorapack** (base only) | **Lorapack** (+LoRA) | vs. best baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| enwik8, last 5 MB *(held out from training)* | 5,000,000 | 1,453,944 | 1,402,922 | 1,393,271 | 1,049,303 | **1,045,826** | −24.9% |
| C4 web text, 20 files *(held out)* | 745,573 | 283,320 | 239,270 | 226,896 | 176,481 | **176,481** | −22.2% |
| Python, 22 files *(held out)* | 241,694 | 60,144 | 52,081 | 47,336 | 36,897 | **36,897** | −22.1% |
| Canterbury corpus *(never seen)* | 2,810,784 | 493,168 | 490,662 | 497,093 | 1,964,496 | **458,780** | −6.5% |
| Calgary corpus, 14 files *(never seen)* | 3,141,622 | 843,940 | 822,542 | 840,781 | 1,483,512 | **767,941** | −6.6% |
| Silesia corpus, first 1 MiB of each file *(never seen)* | 12,582,912 | 4,147,532 | 4,199,624 | 4,411,276 | 10,477,073 | 4,683,490 | **+14.1%** (bzip2: 4,102,930) |

The benchmark corpora hide a split by data type. The model was trained on text and code only:

| Canterbury + Calgary + Silesia files | Files | Lorapack vs. best baseline (total) | Smallest on |
|---|---:|---:|---:|
| Text-like (prose, source, markup, dictionary, ...) | 23 | **−10.9%** (−16.5% vs. xz) | 20 of 23 |
| Binary (executables, images, spreadsheet, database, PDF, ...) | 14 | **+22.8%** | 0 of 14 |

Full per-file numbers, including every baseline, are in [`bench/results/`](bench/results) and in the appendix of the paper.

### What the per-file adapters do

- **In distribution they add almost nothing.** 0.33% on the 1 MB enwik8 pieces, and the search never chose them for
  any of the 42 smaller web/Python files: their size (about 250–6,000 bytes) is more than they save on a few KB of data.
- **Out of distribution they matter.** On the 23 text-like benchmark files adapters were chosen for 19 and saved
  0.4–52% per file (mean 11.9%), taking the base model from "about as good as xz" to clearly better than every baseline.
  On binary data the base model alone is *worse than storing the file* (11.8 MB output for 9.8 MB input); adapters cut
  that by 65%, which is still 23% above the best baseline.
- **The adaptive predictors do most of the work.** On the validation split, hiding them from the network raises the loss
  by 28%. Training on 10% of the data costs only 0.7%; model width and training length matter more.

### Read this before quoting the numbers

- **The base model is not free.** The 5.3 MB base model is a shared prior both sides must already have, and its size is
  not counted above. gzip/xz have no such prior; the zstd dictionary (2.17 MB, trained on the same data) is the fairer
  comparison and is still smaller than the model.
- **Not state of the art.** Context-mixing compressors (PAQ family, cmix) and NNCP were not benchmarked and are expected
  to be strong.
- **Text and code only.** The model loses to every baseline on binary data.
- **Single runs.** One training run per configuration and one measurement per file; no variance estimates.
- **Some overlap with training remains** in the in-distribution suites (5–6% of 32-byte windows for enwik8 and Python,
  mostly boilerplate). Three test and seven validation Python files that shared more than 20% of their windows with
  training files were removed first. The benchmark corpora overlap by under 0.2%. See `bench/results/overlap_*.tsv`.
- **One smoke test touched the test data:** a base-only run of an intermediate model on Canterbury, to check the benchmark
  script. No decision was based on it.
- **Silesia is truncated** to the first 1 MiB of each file (neural decoding of 211 MB is impractical), and the Canterbury
  and Calgary archives came from the Internet Archive's copy because the corpus site was down (member sizes verified).
- **Speed.** Decoding is about 82 KB/s on one core of an Intel i7-8700 (slower on binary data). Compression with the adapter
  search takes minutes per MB.

The accompanying paper discusses all of this in detail: [`paper/paper.pdf`](paper/paper.pdf).

## How it works

- **Model.** A byte-level predictor: a small MLP (2 hidden layers of 768 units, 1.32 M parameters) over the previous
  12 bytes plus the outputs of 13 *adaptive predictors*. Those learn from the data as it is coded and cost no side
  information: hashed order-1 to order-12 contexts (orders 1, 2, 3, 4, 5, 6, 8, 12), current-word and previous-word contexts,
  a sparse context, a column/line-above context, and a long-range match model.
- **LoRA.** Rank-r adapters on the first, second and output layers. The base stays frozen; only the adapters are
  trained, with Adam, on the file itself.
- **Adapter cost.** Adapters are quantized (4–6 bits per weight), arithmetic-coded, and stored in the file, so the
  encoder only uses them when they pay for themselves.
- **Coding.** 64-bit range coder driven by the model's probabilities, with a floor on every symbol's probability so
  any byte stays encodable.
- **Determinism.** Encoder and decoder must compute identical floating-point results. The code uses fixed
  summation orders, its own `exp`, no fast-math, and no threading in the decoder. This has been tested on one
  machine only; cross-machine decoding is untested.
- **GPU for training only.** `tools/gpu_train.py` (Numba/CUDA) trains the same model about 5× faster than the CPU
  trainer on a GTX 1060. Coding is deliberately CPU-only: bit-exact decoding needs fixed-order arithmetic, which GPU floating
  point does not guarantee, and one byte at a time a GPU is slower for a model this small.

## Quick start

Requires a Rust toolchain; the GPU trainer additionally needs Python with `numpy` and `numba` and a CUDA toolkit.

```bash
cargo build --release --examples
cargo test --release            # gradient checks, coder and end-to-end round-trip tests
```

**1. Get the data and build the splits** (downloads about 170 MB from the public sources; every download's SHA-256
is recorded). Nothing on your machine is used:

```bash
python bench/prepare_data.py /path/to/data
./target/release/examples/overlap /path/to/data/train /path/to/data/test > overlap_test.tsv
./target/release/examples/overlap /path/to/data/train /path/to/data/val  > overlap_val.tsv
python bench/drop_near_duplicates.py overlap_test.tsv /path/to/data/excluded/test 20
python bench/drop_near_duplicates.py overlap_val.tsv  /path/to/data/excluded/val  20
```

**2. Train a base model** on the training split only, reporting validation bits/byte (the validation files are never
trained on). On the GPU:

```bash
./target/release/lorapack export-feats /path/to/data/train --out /path/to/data/gpu/train
./target/release/lorapack export-feats /path/to/data/val   --out /path/to/data/gpu/val
python tools/gpu_train.py --train /path/to/data/gpu/train --val /path/to/data/gpu/val --out base.ncb \
    --k 12 --d 16 --h 768 --steps 100000 --batch 512
```

or on the CPU (several times slower):

```bash
./target/release/lorapack train-base /path/to/data/train --out base.ncb --k 12 --d 16 --h 768 \
    --steps 100000 --batch 512 --max-bytes 400000000 --val /path/to/data/val --eval-every 10000
```

`lorapack eval <files> --base base.ncb` prints the ideal code length (bits/byte) per file and per suite.

**3. Compress** (the sender), searching adapter ranks/layers/bit-widths and keeping the smallest result:

```bash
./target/release/lorapack compress input.txt input.ncz --base base.ncb \
    --ranks 0,1,2 --masks 4,7 --qbits 4,5,6 --epochs 15
```

`--ranks 0` is the base-only candidate (it is always worth including); `--masks` is a bitmask of adapted layers
(1 = first, 2 = second, 4 = output).

**4. Decompress** (the receiver, with the same `base.ncb`):

```bash
./target/release/lorapack decompress input.ncz output.txt --base base.ncb
```

A fingerprint of the base model is stored in every file; decoding with a different base is rejected.

**5. Reproduce the test benchmark** (evaluate once, with the model frozen). You need `zstd` dictionaries trained on the
training split (`zstd --train-fastcover -r train --maxdict=112640` and `--maxdict=2172528`):

```bash
BASE=base.ncb ZDICT_SMALL=small.dict ZDICT_LARGE=large.dict bench/run_all.sh /path/to/data bench/results
python bench/make_tables.py bench/results paper/generated      # then build paper/paper.tex
```

The model that produced the results above is not committed; its SHA-256 is in
[`bench/results/base_sha256.txt`](bench/results/base_sha256.txt) and the training logs are in
[`bench/results/logs/`](bench/results/logs). Training is seeded, but the GPU trainer's atomic additions make it
non-bit-reproducible, so a retrained model will differ slightly.

## Repository layout

| Path | Contents |
|---|---|
| `src/model.rs` | Network, LoRA, forward and hand-written backward pass |
| `src/pred.rs` | Adaptive predictors (order-N, word, sparse, column, match) |
| `src/rc.rs` | Range coder and adaptive model for adapter weights |
| `src/codec.rs` | File format, adapter quantization, encode/decode, candidate search |
| `src/train.rs` | Multi-threaded Adam training, adapter fine-tuning, validation (`evaluate`) |
| `tools/gpu_train.py` | CUDA (Numba) trainer for the base model; includes a finite-difference gradient check |
| `examples/overlap.rs` | Contamination check: share of each evaluation file's 32-byte windows found in the training data |
| `bench/prepare_data.py` | Downloads the public datasets and builds the train / validation / test splits |
| `bench/drop_near_duplicates.py` | Removes evaluation files that are near-duplicates of training data |
| `bench/bench.sh`, `run_all.sh` | Benchmark against gzip, bzip2, xz, zstd (+dictionaries) and Brotli, with round-trip verification |
| `bench/summarize.py`, `make_tables.py` | Aggregate the per-file TSVs; generate the paper's tables |
| `bench/results/` | Raw per-file results, contamination tables, training logs, validation experiments |
| `paper/` | The paper: `paper.pdf`, built from `paper.tex` by `build_pdf.ps1` |

## Limitations and status

This is a research prototype.

- Both parties must hold a bit-identical base model; there is no model distribution mechanism.
- Decoding is slow and sequential by nature of the method.
- The base model only knows text and code; binary formats and already-compressed data are handled badly.
- Cross-machine determinism of the CPU coder is untested.
- Training used one seed per configuration; differences of a fraction of a percent between models are not meaningful.

## License

Copyright (C) 2026 Daniel Rotkopf.

Lorapack is free software, released under the [GNU General Public License v3.0 or later](LICENSE). You can
redistribute it and/or modify it under the terms of that license. It is distributed in the hope that it will be
useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR
PURPOSE.

The datasets keep their own licenses (enwik8: Wikipedia, CC BY-SA; C4: ODC-By; CodeParrot: the original repositories'
licenses; Canterbury, Calgary, Silesia: free for research use). They are downloaded, not redistributed here.

## Author

Daniel Rotkopf
