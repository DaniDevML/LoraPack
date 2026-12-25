# Integer recurrent base model (6 layers, width 256)

A recurrent base of 5.8 M int8 parameters that keeps the 13 predictor inputs and the per-predictor logit biases of the
MLP base and runs on the integer coder, so files decode identically on every CPU.

## Network

The 38 slot embeddings (12 context bytes, 13 predictor bytes, 13 confidence buckets; 16-d each) are projected to 256
channels. Six layers follow, each with

- **time mix**: a gate and a candidate from the current and previous byte's channels, then `h += z (c - h)` per channel
  (a gated linear recurrence in the spirit of minGRU / RWKV), added back through a 256 x 256 matrix;
- **channel mix**: 256 -> 1152 -> 256 with a clipped ReLU.

Because the recurrence is linear in `h`, training needs only large matrix products plus a small per-channel scan, with
no Triton kernels: `tools/train_rec.py` sends the products to cuBLAS (the DLL of the CUDA toolkit, `tools/cublas.py`) and
does the rest in Numba kernels. The integer formulas are at the top of `src/rec.rs`; model files start with `NCR1`.

## Keeping the stream in range

The residual stream is clipped to +-4 wherever it is read, and no gradient passes through a clipped value. With nothing
holding it back, training pushes it outside: in a run at a constant learning rate of 2e-3, the validation score went from
1.697 bits per byte after about 9,800 steps to 1.929 after 19,800, and at step 27,000 between 55 % and 85 % of the values
read by each layer were on the clip. The trainer therefore adds a penalty on stream values outside +-3 (`--reg-stream
0.1`), one on candidate pre-activations outside +-1 (`--reg-cand 0.01`) and weight decay (`--wd 0.05`). With them the
score was 1.514 at step 10,000 and no value was on the clip. These only change training, not the integer model format.
The pilot below was trained without them.

## Training data (8 GB)

| source | GB | notes |
|---|---|---|
| Wikipedia: enwik8 bytes 0-90M, enwik9 bytes 100M-1000M | 1.98 | each piece used twice |
| C4-en training shards 1-4 | 3.0 | |
| CodeParrot-clean training files 2-4 | 2.2 | |
| files from Debian bookworm binary packages | 0.8 | executables, libraries, fonts, locale data |

enwik8 bytes 90M-100M and the official C4 and CodeParrot validation splits are not used. Before training, documents with
more than 20 % of their 32-byte windows in a validation or test file are dropped, and every copied stretch of 256 bytes or
more is cut (`examples/overlap.rs --drop`). Short shared text remains: licence headers in Python files, runs of near-blank
pixels in `pic`, `ptt5` and `mr`, and a press release that fills most of `web_test_40.txt`.

## Pilot: 1 GB

One pass over 1 GB (the first 16 shards; 40,691 steps, about 4.7 h on a GTX 1060), learning rate 2e-3 with a cosine
decay and 1000 warmup steps. Validation files, bits per byte with the integer engine:

| base model | parameters | enwik8 | Python | web | all |
|---|---|---|---|---|---|
| int8 MLP 2 x 3072 | 12.2 M | 1.664 | 1.186 | 1.869 | 1.663 |
| GRU 432 (float) | 1.32 M | 1.552 | 1.349 | 1.886 | 1.593 |
| this model, 1 GB pilot | 5.8 M | 1.547 | 1.007 | 1.716 | 1.536 |

The models were trained on different data, so the table does not isolate the architecture. Part of the Python gain may
come from the licence headers that the training and validation files still share. The trainer's simulation gave 1.531 on
all the validation files.

## Full run: 8 GB

One pass over the 8 GB (325,521 steps, about 34 h on the GTX 1060), learning rate 2e-3 with 1000 warmup steps and a
cosine decay to 1e-4, with the penalties above. Same validation files, bits per byte with the integer engine:

| base model | training data | enwik8 | Python | web | all |
|---|---|---|---|---|---|
| this model, pilot | 1 GB | 1.547 | 1.007 | 1.716 | 1.536 |
| this model, full run | 8 GB | 1.266 | 0.795 | 1.443 | 1.262 |

The full run scores 18 % fewer bits than the pilot. The model is the best one of the hourly scorings (step 323,122, a 6.0 MB
file), so it was chosen on these files; in the trainer's simulation it scored 1.2615, against 1.2625 for the final step,
so the choice makes little difference.

### Test files

The 8 GB model (`lorapack_int_recurrent_8gb.ncr` in the `variants-v1` release) coded every test file with the integer
engine as a single block, without adapters; all 84 files decompressed to the original bytes. Sizes are whole output
files. Bits per byte over 83 distinct files (`pic` is the same file as `ptt5`); Calgary is shown without `pic`, as in the
tables for the other base models:

| suite | bytes | MLP base | MLP + adapters | GRU | int8 MLP | **this model** | best classical |
|---|---|---|---|---|---|---|---|
| enwik8 | 5,000,000 | 1.679 | 1.674 | 1.501 | 1.607 | **1.220** | 2.062 (PPMd) |
| web | 745,573 | 1.895 | 1.895 | 1.828 | 1.808 | **1.398** | 2.435 (zstd with dictionary) |
| Python | 241,694 | 1.224 | 1.224 | 1.317 | 1.162 | **0.796** | 1.567 (zstd with dictionary) |
| Canterbury | 2,810,784 | 2.542 | 1.303 | 2.546 | 2.553 | **1.123** | 1.397 (brotli) |
| Calgary | 2,628,406 | 2.591 | 2.160 | 2.574 | 2.614 | **1.820** | 2.208 (PPMd) |
| Silesia (first MiB of each) | 12,582,912 | 3.580 | 2.916 | 3.658 | 3.645 | 2.694 | **2.490** (PPMd) |
| all | 24,009,369 | 2.878 | 2.337 | 2.879 | 2.898 | **2.048** | 2.273 (PPMd) |

Its output is smaller than the MLP base alone on all 83 files, than the MLP with its best adapter on 77, and than every
classical compressor tested on 70. On Silesia, PPMd is still smaller in total.

How to read the table:

- The other neural models were trained on the far smaller first data set, so this compares trained models, not
  architectures.
- The model was chosen on the validation files, not on these.
- The overlap filter leaves short shared text, listed under the training data above.
- The files were decoded on the machine that compressed them; this run did not check decoding on another CPU.

Per-file sizes are in `bench/results_rec/test.tsv`, the model's SHA-256 in `bench/results_rec/model_sha256.txt`; rerun with
`bench/score_int.sh <data>/test <run>/best.ncr bench/results_rec/test.tsv`.

### Speed

Measured once on a 12-thread desktop CPU with the first 256 KB of `enwik8_val_0.txt`; both files decompressed to the
original bytes.

| blocks and threads | compressed bytes | compress | decompress |
|---|---|---|---|
| 1 | 42,620 | 5.8 KB/s | 5.7 KB/s |
| 8 | 42,983 (+0.9 %) | 31.3 KB/s | 30.4 KB/s |

## Reproducing

    python -I bench/prepare_data_v2.py <data>/v2 download
    python -I bench/prepare_data_v2.py <data>/v2 pack
    cargo run --release --example overlap -- --drop 20 <data>/v2/shards <data>/val <data>/test <data>/v2/val_bin
    cargo run --release -- feats <data>/v2/shards                     (about 210 GB of predictor features)
    cargo run --release -- export-feats <data>/val --out <data>/v2/val/val
    python tools/train_rec.py --shards <data>/v2/shards --val <data>/v2/val/val --out <run> --bytes 8e9 --lr 2e-3 --warmup 1000

The run keeps its settings in `<run>/run.json`. It writes a checkpoint and the integer model `<run>/model.ncr` every
15 minutes and can be stopped at any time; `python tools/train_rec.py --out <run>` continues it, with the learning rate and
the data order depending on the step only. Every hour it scores the validation files (files longer than 64 KB in pieces
of that length, so these scores differ slightly from `lorapack eval`) and keeps the best model so far in `<run>/best.ncr`.

    lorapack eval <dir> --base <run>/model.ncr
    lorapack compress <file> <out> --base <run>/model.ncr [--blocks N --threads N]
