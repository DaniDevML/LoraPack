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

Everything below uses **public data only**, fixed train / validation / test splits that are disjoint by file and byte range (the test set was coded twice, see below), and a base model
trained on 220 MB of Wikipedia (enwik8), web text (C4) and Python (CodeParrot). The base model (1.3 M parameters, 5.3 MB) is
[released here](https://github.com/DaniDevML/LoraPack/releases/tag/base-v1). All 84 test files were decompressed and compared byte-for-byte
(0 failures). Sizes in bytes, lower is better. Baselines run at their strongest settings: zstd uses `--ultra -22` (also with a 2.17 MB dictionary
trained on the *same* training data, "zstd+D"), PPMd is 7-Zip 26.04 `-m0=PPMd -mx=9` (about 32 bytes of container per file).

| Test suite | Raw | xz -9e | Brotli | PPMd | zstd+D | **Lorapack** (base only) | **Lorapack** (+LoRA) | vs. best baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| enwik8, last 5 MB *(held out from training)* | 5,000,000 | 1,453,944 | 1,402,922 | 1,288,872 | 1,393,186 | 1,049,464 | **1,046,108** | −18.8% (PPMd) |
| C4 web text, 20 files *(held out)* | 745,573 | 283,320 | 239,270 | 251,070 | 226,896 | 176,591 | **176,591** | −22.2% (zstd+D) |
| Python, 22 files *(held out)* | 241,694 | 60,144 | 52,081 | 64,104 | 47,329 | 36,985 | **36,985** | −21.9% (zstd+D) |
| Canterbury corpus *(never seen)* | 2,810,784 | 493,168 | 490,662 | 575,290 | 496,988 | 893,221 | **457,762** | −6.7% (Brotli) |
| Calgary corpus, 14 files *(never seen)* | 3,141,622 | 843,940 | 822,542 | 773,869 | 840,685 | 924,950 | **766,854** | −0.9% (PPMd) |
| Silesia corpus, first 1 MiB of each file *(never seen)* | 12,582,912 | 4,147,532 | 4,199,624 | 3,916,915 | 4,410,085 | 5,631,378 | 4,585,973 | **+17.1%** (PPMd) |

**The last column is generous to Lorapack on the corpora.** It compares with one baseline per suite, while Lorapack keeps the best of up to 14
candidates per file. Against the best of the eight baselines *for each file* (plus one byte to name it), Lorapack is 6.0% **larger** on Canterbury,
2.6% larger on Calgary and 19.3% larger on Silesia; on enwik8, web and Python nothing changes. Over all 83 test files it is 2.8% larger than PPMd,
even without counting the model (with the later rate-aware adapter fit, below, it is 2.2% smaller). Charging the 5.27 MB model, it takes about 78–123 MB of data like the training data to repay it.

The benchmark corpora hide a split by data type. The model was trained on text and code only. The split was made *after* seeing the first results,
so read it as a description, not a tested hypothesis (`pic` is identical to `ptt5` and counted once):

| Canterbury + Calgary + Silesia files | Files | Lorapack vs. best baseline (total) | Smallest on |
|---|---:|---:|---:|
| Text-like (prose, source, markup, dictionary, ...) | 23 | **−5.6%** (PPMd; −17.7% vs. xz) | 19 of 23 |
| Binary (executables, images, spreadsheet, database, PDF, ...) | 13 | **+20.4%** (xz) | 0 of 13 |

**Compared with the best published compressors, Lorapack is far behind.** Published figures (not run here; tar-based or other settings) put cmix at 546,128
bytes on the 14 Calgary files and 291,395 on the 11 Canterbury files, and `paq8l -8` at 594,796 on `calgary.tar`: 22–36% smaller than Lorapack's
766,854 and 457,762. See the paper, Table "published".

Full per-file numbers, including every baseline, are in [`bench/results/`](bench/results) and in the appendix of the paper.

### What the per-file adapters do

- **In distribution they add almost nothing.** 0.32% on the 1 MB enwik8 pieces, and the search never chose them for any of the 42 smaller web/Python
  files: their size (about 250–6,000 bytes) is more than they save on a few KB of data.
- **Out of distribution they matter.** On the 23 text-like benchmark files adapters were chosen for 19 and saved 0.3–41% per file (mean 10%).
  On binary data they cut the base model's output by 26% (the base model alone is poor there), which is still 20% above the best baseline.
- **Sending, learning while coding, or both.** At matched training budgets (16 passes over a file for each), over all 83 test files: an adapter
  fitted with a rate term and sent gives 2.223 bits per byte, a sent adapter that keeps adapting (`hybrid`) 2.238, the best of 16 online settings
  2.255, the one fixed online setting 2.309, the base model alone 2.878 and PPMd 2.273. Which is smallest depends on the file: online under 50 KB
  and on text-like files, the hybrid from 50 to 600 KB, the sent adapter on large binary files. In distribution every mode is worth about 1% or less.
  One seed per mode. Tables: the paper, and `bench/results_fair/test.tsv` (`bench/run_fair.sh`, `bench/study_table.py`).
- **Long files that no earlier run had coded.** On everything after the first MiB of each Silesia file (199 MB in files of 4–50 MB) the base model
  gives 3.052 bits per byte, online adaptation with its fixed setting 2.060, and PPMd 1.768, which is smaller on all 12 files (on the text ones
  online is 6.5% larger). So the advantage over PPMd on text does not carry over from the first 1–2 MiB to long files. The adapter search was not
  run on these. Rows: `bench/results_unseen/` (`bench/run_unseen.sh`, `bench/unseen_table.py`).
- **Seeds.** With the first run's settings the totals over three seeds are stable on text (the search varies by 0.40% on the text-like corpus files
  and 0.03% on enwik8, online adaptation by 0.04%), less so for the search on binary files (2.75% in total; `kennedy.xls` takes 80,547 to 133,800
  bytes).
- **The adaptive predictors do most of the work.** On the validation split, hiding them from the network raises the loss by 28%.
  Training on 10% of the data costs only 0.7% for the 384-unit model; width and training length matter more.
- **The escape.** Mixing the network with an adaptive order-0 model (fixed-share Bayesian weights) keeps the worst case near the order-0 entropy;
  without it the base model alone was larger than the input on binary files. It costs about 0.02% on text.

### Read this before quoting the numbers

- **The base model is not free.** The 5.3 MB base model is a shared prior both sides must already have, and its size is not counted above.
  The zstd dictionary (2.17 MB, trained on the same data) is the closest comparison and is still smaller than the model.
- **Not state of the art.** PAQ-family compressors and cmix were not run here (published figures above are much smaller).
- **Text and code only.** The model loses to every baseline on binary data.
- **Few training runs.** The MLP, GRU and int8 base models were trained with three seeds and scored without adapters (the MLP's total moved by 0.14%);
  every adapter result uses one base model. Adaptation was also repeated with three seeds.
- **The test set was coded twice.** The first run (commit `c91c229`) led to the escape, a CRC-32, stronger baselines (zstd -22, PPMd), the
  capped "base only" column and the online mode. Several choices were therefore made after seeing test results; the paper lists them under
  Limitations, including the comparison of modes above (its settings were chosen on validation files).
- **Some overlap with training remains** in the in-distribution suites (5–6% of 32-byte windows for enwik8 and Python, mostly boilerplate).
  Three test and seven validation Python files that shared more than 20% of their windows with training files were removed first. The benchmark
  corpora overlap by under 0.2%. See `bench/results/overlap_*.tsv`.
- **Silesia is split.** The main tables use the first 1 MiB of each file (neural coding of 211 MB is slow); the rest was scored separately, above.
  The Canterbury and Calgary archives
  came from the Internet Archive's copy because the corpus site was down (member sizes verified).
- **Speed.** Decoding is about 76 KB/s on one core of an Intel i7-8700 (slower on binary data and in online mode). Compression with the
  adapter search takes minutes per MB.
- **Cross-machine decoding.** CI encodes samples on x86-64 Linux and decodes them on Windows, macOS (arm64), Linux aarch64 and a forced portable
  x86-64 path, in all three modes. This is evidence for a few small files, not a proof for every file.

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
  any byte stays encodable. The probabilities are mixed with an adaptive order-0 model (fixed-share Bayesian weights), which bounds the
  worst case on data the network does not know. Every file stores the CRC-32 of the original, checked on decode.
- **Online adaptation (optional).** `--online rank:mask:lr:every` learns the adapter *while coding* instead of transmitting it; the decoder
  repeats the training (about 13x slower decoding).
- **Rate term and hybrid (optional).** `--rate 1` counts the cost of the adapter while fitting it; `--hybrid rank:mask:lr:every` sends a fitted
  adapter and keeps adapting it while coding.
- **Determinism.** Encoder and decoder must compute identical floating-point results. The code uses fixed
  summation orders, its own `exp`, no fast-math, and no threading in the decoder. CI decodes files encoded on x86-64 Linux on Windows, macOS (arm64),
  Linux aarch64 and a forced portable x86-64 path (`LORAPACK_NO_AVX2=1`), in all four modes (base only, sent adapter, online, hybrid).
- **GPU for training only.** `tools/gpu_train.py` (Numba/CUDA) trains the same model about 5× faster than the CPU
  trainer on a GTX 1060. Coding is deliberately CPU-only: bit-exact decoding needs fixed-order arithmetic, which GPU floating
  point does not guarantee, and one byte at a time a GPU is slower for a model this small. (The integer-only base model below does not have the first problem; its GPU coder is on the `legacy` branch.)

## Other base models (experiments)

The base network can be replaced; the `--base` file's header selects the model family for `eval`, `compress` and `decompress`. Same data, splits, predictors, escape and CRC-32 throughout.

| Base | Parameters | enwik8 test | web | Python | all 83 files | Decode (1 core) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| MLP (the release `base-v1`) | 1.3 M | 1.679 | 1.895 | 1.224 | 2.878 | 76 KB/s | adapters on any layer |
| GRU (`src/gru.rs`) | 1.3 M | 1.501 | 1.828 | 1.317 | 2.879 | 12.0 KB/s | adapters on the output layer; 39 of 83 files choose one |
| int8 MLP (`src/q8.rs`) | 12.2 M | 1.607 | 1.808 | 1.162 | 2.898 | 24.7 KB/s (140 on 12 threads, 256 blocks) | integer-only, bit-exact CPU/GPU; no adapters |
| integer recurrent (`src/rec.rs`) | 5.8 M | **1.220** | **1.398** | **0.796** | **2.048** | 5.7 KB/s (30 on 8 threads, 8 blocks) | integer-only; no adapters; trained on 8 GB, the others on far less |

Bits per byte, base model alone, training seed 42. Over seeds 42–44 (`bench/run_seeds.sh`, `bench/score_seeds.sh`, `bench/seed_table.py`; rows in
`bench/results_seeds/`) the totals over all 83 files are 2.878 ± 0.002 (MLP), 2.874 ± 0.007 (GRU) and 2.914 ± 0.015 (int8); against the MLP of the same seed
the GRU is 10.3–10.6% smaller on enwik8 and 7.3–10.0% larger on Python, and the int8 model 3.1–4.3% smaller on enwik8. Details, the adapter question and the training commands: [`docs/recurrent-base.md`](docs/recurrent-base.md), [`docs/int8-gpu.md`](docs/int8-gpu.md), [`docs/recurrent-int8.md`](docs/recurrent-int8.md); the paper has them in Appendix A.
The int8 model can be coded on a GPU and read on a CPU (or the reverse) byte for byte, but the GPU was not faster on a GTX 1060, so that code lives on the **`legacy`** branch together with instructions to
run, change and extend it (`LEGACY.md`). The trained GRU, int8 and integer recurrent models are in the [`variants-v1` release](https://github.com/DaniDevML/LoraPack/releases/tag/variants-v1); the trainers are `tools/gpu_train_gru.py`, `tools/qat_train.py` and `tools/train_rec.py`.

## Quick start

Requires a Rust toolchain; the GPU trainer additionally needs Python with `numpy` and `numba` and a CUDA toolkit.

```bash
cargo build --release --examples
cargo test --release            # gradient checks, coder and end-to-end round-trip tests
```

**1. Get the data and build the splits** (downloads about 170 MB from the public sources). The dataset revisions are
pinned and every download must have the SHA-256 recorded in [`bench/data_manifest.json`](bench/data_manifest.json);
the hashes of the training files are in [`bench/train_files.sha256`](bench/train_files.sha256) (for the 8 GB set:
`bench/data_manifest_v2.json` and `bench/train_shards.sha256`). Nothing on your machine is used:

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

**Or download the model used in the paper** (SHA-256 in `bench/results/base_sha256.txt`):

```bash
curl -L -o base.ncb https://github.com/DaniDevML/LoraPack/releases/download/base-v1/lorapack_base_h768.ncb
```

**3. Compress** (the sender), searching adapter ranks/layers/bit-widths and keeping the smallest result:

```bash
./target/release/lorapack compress input.txt input.ncz --base base.ncb \
    --ranks 0,1,2 --masks 4,7 --qbits 4,5,6 --epochs 15
```

`--ranks 0` is the base-only candidate (it is always worth including); `--seed N` varies the adapter initialisation; `--masks` is a bitmask of adapted layers
(1 = first, 2 = second, 4 = output).

**4. Decompress** (the receiver, with the same `base.ncb`):

```bash
./target/release/lorapack decompress input.ncz output.txt --base base.ncb
```

A fingerprint of the base model is stored in every file; decoding with a different base is rejected.

**5. Reproduce the test benchmark** (with the model and settings frozen first). The baselines use `zstd` dictionaries trained
on the training split (`zstd --train-fastcover -r train --maxdict=112640` and `--maxdict=2172528`); the ones used here are
`zstd_small.dict` and `zstd_large.dict` in the [`variants-v1` release](https://github.com/DaniDevML/LoraPack/releases/tag/variants-v1):

```bash
BASE=base.ncb ZDICT_SMALL=small.dict ZDICT_LARGE=large.dict bench/run_all.sh /path/to/data bench/results
python bench/make_tables.py bench/results paper/generated      # then build paper/paper.tex
```

The model that produced the results above is the [`base-v1` release](https://github.com/DaniDevML/LoraPack/releases/tag/base-v1);
its SHA-256 is in [`bench/results/base_sha256.txt`](bench/results/base_sha256.txt) and the training logs are in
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
| `src/gru.rs`, `tools/gpu_train_gru.py` | GRU base model: CPU inference with output-layer adapters, and its GPU (BPTT) trainer |
| `src/q8.rs`, `tools/qat_train.py`, `tools/fast_gemm.py` | Integer-only int8 base model: CPU engine, quantization-aware GPU trainer, fast CUDA matrix products |
| `bench/q8_run.py`, `compare_models.py`, `make_variant_tables.py` | Benchmark the int8 model; compare result sets; the paper's table of base models |
| `bench/results_gru/`, `results_mlp_output_only/`, `results_q8/` | Raw per-file results of the base-model experiments |
| `docs/` | Write-ups of the GRU and int8 experiments and of the work on long files |
| `bench/run_seeds.sh`, `score_seeds.sh`, `seed_table.py` | Further training seeds of the base models: train (restartable), score, tabulate |
| `examples/overlap.rs` | Contamination check: share of each evaluation file's 32-byte windows found in the training data |
| `bench/prepare_data.py` | Downloads the public datasets and builds the train / validation / test splits |
| `bench/drop_near_duplicates.py` | Removes evaluation files that are near-duplicates of training data |
| `bench/bench_online.sh` | Online-adaptation benchmark (first configuration fixed in advance; the rest is a test-selected grid) |
| `bench/run_fair.sh`, `bench/study_table.py` | Two-part, online and hybrid at equal budgets (`lorapack study`), tabulated by file size |
| `ci/`, `.github/workflows/ci.yml` | Unit tests on four platforms and the cross-machine decode test with the released model |
| `bench/bench.sh`, `run_all.sh` | Benchmark against gzip, bzip2, xz, zstd (+dictionaries) and Brotli, with round-trip verification |
| `bench/summarize.py`, `make_tables.py` | Aggregate the per-file TSVs; generate the paper's tables |
| `bench/results/` | Raw per-file results, contamination tables, training logs, validation experiments |
| `paper/` | The paper: `paper.pdf`, built from `paper.tex` by `build_pdf.ps1` |

## Limitations and status

This is a research prototype.

- Both parties must hold a bit-identical base model; there is no model distribution mechanism.
- Decoding is slow and sequential by nature of the method.
- The base model only knows text and code; binary formats and already-compressed data are handled badly.
- Cross-machine determinism (decoding, and the adapter search producing the same bytes) is tested in CI on a few small
  files, not on every file.
- One base-model training run per configuration; differences of about 1% between models are not meaningful.

## License

Copyright (C) 2026 Daniel Rotkopf.

Lorapack is free software, released under the [GNU General Public License v3.0 or later](LICENSE). You can
redistribute it and/or modify it under the terms of that license. It is distributed in the hope that it will be
useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR
PURPOSE.

**The trained base model weights** (the [`base-v1` release](https://github.com/DaniDevML/LoraPack/releases/tag/base-v1)) are released under the
[Apache License 2.0](LICENSE-MODEL), separately from the GPL-licensed code; see [`NOTICE`](NOTICE). The weights were trained on third-party data
(below); the Apache licence covers the weights as released by the author and does not change the licences of that data.

The datasets keep their own licenses (enwik8: Wikipedia, CC BY-SA; C4: ODC-By; CodeParrot: the original repositories'
licenses; Canterbury, Calgary, Silesia: free for research use). They are downloaded, not redistributed here.

## Author

Daniel Rotkopf
