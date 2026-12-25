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
so the choice makes little difference. The test files have not been scored. The note above on Python licence headers
applies here too.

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
