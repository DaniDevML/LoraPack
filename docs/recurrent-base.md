# Experiment: a GRU base model in place of the MLP

Branch `exp/recurrent-base` (from `dev`; `dev` is untouched). This replaces the feed-forward base with a small gated recurrent
network (GRU) of about the same size, keeps everything else (training data and splits, the 13 adaptive history predictors as inputs,
the coder, the escape, CRC-32, the adapter search) and compares the two.

## Model

| | MLP base (dev) | GRU base (this branch) |
|---|---|---|
| inputs per byte | 12 context bytes + 13 predictor bytes + 13 confidence buckets (16-d embeddings, 608 inputs) | previous byte (32-d) + the same 13 predictor bytes and 13 buckets (16-d each), 448 inputs |
| body | 2 ReLU layers of 768 | one GRU layer, hidden state 432, carried from byte to byte |
| output | 256-way softmax + per-predictor logit biases | the same |
| parameters | 1.31 M | 1.32 M (1,320,040) |
| file | `lorapack_base_h768.ncb` | `gru_final.ncg` (5.3 MB, SHA-256 in `bench/results_gru/model_sha256.txt`) |

Training (`tools/gpu_train_gru.py`, Numba CUDA, own kernels): truncated back-propagation through time, 128 parallel streams of 64
bytes per step with the hidden state carried across windows, Adam with cosine schedule (3e-3), gradient clipping 1.0.
14,000 steps = 114.7 M bytes (about 1.6 epochs of the training split), 6,915 s on the GPU while it was shared with another
training job. Same training, validation and test files as the MLP.

Decoding stays deterministic on the CPU: fixed-order f32 kernels (the same approach as the MLP), the input projections are
table lookups (like layer 1 of the MLP), the recurrent step is one dense 432 x 1296 product. The portable path (`LORAPACK_NO_AVX2=1`)
decodes files written by the AVX2 path.

LoRA adapters are applied to the **output layer only** for the GRU. A GRU would need back-propagation through time inside the
adapter search to adapt the inner layers, so the search instead precomputes the hidden states once per file and fits the adapter
on the output layer (cheap, and decoding is bit-identical because `bo + Wo*h` is computed in the same order). For a like-for-like
comparison the MLP was also run with output-layer-only adapters (`--masks 4`, "MLP out-only"); the MLP result with adapters on all layers
(dev, as published) is shown too.

## Results

Bits per byte over the whole test split of each suite (83 files that exist in every column; the full test run, round-trip verified,
raw numbers in `bench/results_gru/`, `bench/results_mlp_output_only/`, `bench/results/`). "base" is the shared model alone, with the escape
and CRC; "+LoRA" is the best of the adapter search per file.

| suite | bytes | MLP base | MLP +LoRA all layers | MLP +LoRA output only | **GRU base** | **GRU +LoRA output** |
|---|---:|---:|---:|---:|---:|---:|
| enwik8 test split | 5,000,000 | 1.679 | 1.674 | 1.676 | **1.501** | **1.496** |
| web | 745,573 | 1.895 | 1.895 | 1.895 | 1.828 | 1.828 |
| python | 241,694 | 1.224 | 1.224 | 1.224 | 1.317 | 1.317 |
| canterbury | 2,810,784 | 2.542 | 1.303 | 2.412 | 2.546 | 1.370 |
| calgary | 2,628,406 | 2.591 | 2.160 | 2.454 | 2.574 | 2.171 |
| silesia (1 MB pieces) | 12,582,912 | 3.580 | 2.916 | 3.501 | 3.658 | 3.203 |
| all | 24,009,369 | 2.878 | 2.337 | 2.806 | 2.879 | 2.459 |

enwik8 test split in bytes: MLP 1,049,464 (base) / 1,046,108 (+LoRA); GRU 938,021 / 935,122.
Validation split (no adapters, no escape): enwik8 1.7396 -> 1.5524, python 1.2496 -> 1.3492, web 1.9598 -> 1.8862, all 1.7409 -> 1.5928.

Against the reference: NNCP's 542 k-parameter LSTM reports 1.64 bpb on enwik8, LoraPack's MLP 1.674, and the GRU base 1.501 on the
same five test files (the NNCP number is on the full 100 MB enwik8 with its own split, so it is a rough reference only).

### Does the LoRA adapter search still help on a recurrent base?

Yes, where the file differs from the training data, and about as much as on the MLP once the MLP is limited to the same
output-layer adapters.

* GRU: an adapter was chosen for 39 of 83 files and saved 1,263,093 bytes in total (Canterbury 9/11 files, calgary 13/13, silesia 13/13,
  enwik8 5/5, none for the 42 web and python files, which are close to the training distribution).
* MLP with output-layer adapters only: 28 of 83 files, 218,168 bytes saved. MLP with adapters on all layers: 37 of 84 files, 1,642,316 bytes.
* On the enwik8 test files the gain is small for both (0.3 % for the GRU, 0.2-0.3 % for the MLP): the base model already fits that data.
* The GRU's output-layer adapter recovers most of what the MLP only gets by adapting every layer (all test data 2.459 versus 2.337 for the full MLP search,
  against 2.806 for the MLP restricted to the output layer). The recurrent state gives the output layer more to work with.
  Adapting the recurrent weights themselves was not tried.

## Speed (single process on one CPU core, 150 KB of enwik8 test text; a training job was running on the GPU meanwhile)

| | decode | encode (base only) |
|---|---:|---:|
| MLP base | 76 KB/s | 79 KB/s |
| GRU base | 12 KB/s | 12 KB/s |

The GRU is about 6x slower to decode: the recurrent step cannot be turned into table lookups and the 432 x 1296 product is dense,
whereas the MLP has two 768-wide layers where the first is lookups. The adapter search adds time only on the encoder side.

## Conclusions

* At the same parameter count and the same training data, a GRU base gives a clearly better text model: 10.6 % fewer bytes on enwik8 and 3.5 % on web.
  It is worse on Python (7.6 % more bytes) and about equal on the mixed binary/other suites. 14,000 steps was a fixed budget for this experiment; the
  training curve was still going down (train 1.54-1.56 bpb at the end versus 1.70 at step 4,000).
* The price is decode speed: 12 KB/s against 76 KB/s on one core, and deterministic CPU decoding is sequential per stream.
* Adapters keep their value on top of the GRU, in the same places as before.

## Reproducing

```
python tools/gpu_train_gru.py --train E:/lorapack-data/gpu/train --val E:/lorapack-data/gpu/valsub --out gru.ncg --h 432 --steps 14000 --batch 128 --T 64 --lr 3e-3
cargo build --release
target/release/lorapack eval  <dir> --base gru.ncg
target/release/lorapack compress in out --base gru.ncg [--ranks 0,1,2 --qbits 4,5,6]
target/release/lorapack decompress out in2 --base gru.ncg
```

(`gru_final.ncg` is not committed; it is 5.3 MB and was trained locally.)
