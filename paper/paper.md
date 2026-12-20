# Overfit and Proud: Lossless File Compression by Deliberately Memorizing with Low-Rank Adapters on a Shared Base Model

**Daniel Rotkopf**
Independent researcher
December 2026

---

## Abstract

Neural lossless compressors predict each byte of a file with a learned model and encode it with an arithmetic coder.
We study a variant in which sender and receiver share a general-purpose *base model*, and the sender, before
transmitting a file, briefly *overfits low-rank adapters (LoRA)* to that file and sends the quantized adapters
together with the arithmetic-coded payload. The adapters are an explicit cost: they only help when the bits they save
in the payload exceed the bits needed to describe them, so the sender searches over adapter configurations, including
"no adapters", and keeps the smallest output. We implement the system from scratch in Rust, including a hand-derived
backward pass, a deterministic floating-point inference path, and a 64-bit range coder. The base model is a
543k-parameter MLP that mixes the previous 12 bytes with 13 adaptive history predictors (hashed contexts and a match
model) that learn from the data as it is coded. On 19 held-out text-like files (761 KB) the base model alone produces
output 25.8% smaller than `gzip -9` and 20.2% smaller than `xz -9e`; with per-file adapters, 27.5% and 22.0% smaller.
Against `zstd -19` with a dictionary trained on the same corpus, the margin is 14.0%. However, the contribution of the
per-file adapters is small: 2.3% over the base model on the whole set, of which about 80% comes from a single
out-of-distribution file. We report this negative result along with the engineering needed to make the approach
bit-exact, and we discuss several threats to validity, including that the shared base model's size is not charged
to the compressed output and that the model was developed while observing the test set. Decoding runs at roughly
80–100 KB/s on one CPU core. We make no claim of state-of-the-art performance.

**Keywords:** lossless compression, neural compression, arithmetic coding, low-rank adaptation, context mixing

---

## 1. Introduction

Any probabilistic model of byte sequences yields a lossless compressor: encode each byte with an arithmetic coder
using the model's predictive distribution, and the expected output length approaches the model's cross-entropy on the
data [1, 4]. Learned models, from the context-mixing PAQ family [6] to recurrent and attention-based networks [7],
have long been competitive with or better than dictionary-based tools such as DEFLATE [3] and LZMA, at the price of
much slower coding. Recent work has also emphasised that large language models are strong general-purpose compressors [8].

A feature of this setup that is easy to misunderstand is the role of model accuracy. Reconstruction is exactly
lossless *regardless of how good the model is*, because the decoder reproduces the encoder's probabilities and the
arithmetic code is uniquely decodable. A poor model produces a longer output; it does not produce a wrong one. There
is consequently no need to arrange for the model to be "accurate enough" to decode correctly, nor to pad the input.
What matters is the cross-entropy, and the fidelity of the encoder's and decoder's arithmetic (Section 3.6).

If the cross-entropy on *one particular file* is what determines its compressed size, a natural idea is to make the
model fit that file as well as possible. Fitting a model to a single instance and transmitting its parameters is the
premise of implicit-neural-representation compression for images [10], and adapting a sequence model to the data it
is currently predicting is the premise of dynamic evaluation [11]. The cost of the idea is equally clear: the
parameters must be transmitted, so the relevant quantity is the *description length of the adaptation* plus the
payload.

We ask a narrow, empirical question: **if a sender may overfit low-rank adapters [9] to a file on top of a shared base
model, and must pay for those adapters in the compressed file, how much does it help?** To answer it we built a complete
compressor, measured it against standard tools on held-out data, and report the results, including where it fails.

**Contributions.**
(i) A complete, from-scratch Rust implementation of a base-model-plus-LoRA lossless compressor, including training,
quantization of adapters, and a deterministic inference path.
(ii) An evaluation on 19 held-out files and one 778 KB file, with round-trip verification of every output and
comparison against gzip, bzip2, xz, zstd, and zstd with a trained dictionary.
(iii) A candid account of what the per-file adaptation contributes (little, on this data) and what the main
threats to validity are.

We do not claim that the approach is novel in its parts; Section 2 places it relative to prior work.

---

## 2. Related Work

**Statistical and dictionary compressors.** DEFLATE combines LZ77 [2] with Huffman coding [3]; bzip2 uses a
block-sorting transform; LZMA (in `xz`) and Zstandard [12] are modern dictionary coders with entropy coding stages.
Zstandard additionally supports *trained dictionaries*, a shared prior between sender and receiver, which is the
closest non-neural analogue of our shared base model and the reason we include it as a baseline.

**Context mixing.** The PAQ family [6] mixes many adaptive context models with a learned mixer and is among the strongest
general-purpose compressors. Our "adaptive predictors" (Section 3.3) are a much simpler relative of its components.
We did not benchmark against PAQ-family tools or `cmix`.

**Neural lossless compression.** NNCP [7] trains a neural network *online* while coding, so the decoder reproduces the
training from the data decoded so far and no parameters are transmitted. Language-model-based compression with large
pretrained models is studied in [8]. Our setting differs in that adaptation is done by the sender *offline* and
transmitted.

**Per-instance fitting.** COIN [10] compresses an image by overfitting a small network to it and storing the
(quantized) weights. Dynamic evaluation [11] adapts a language model to its recent context at test time. The
combination studied here (a shared pretrained base, low-rank per-instance deltas, and an explicit search over whether
the delta is worth sending) is a straightforward composition of these ideas, not a new principle.

**Low-rank adaptation.** LoRA [9] parameterizes a weight update as a product of two low-rank matrices, which makes the
update compact, our primary reason for choosing it.

---

## 3. Method

### 3.1 Coding and cost model

Let $x_1,\dots,x_n$ be the bytes of a file. A model with parameters $\theta$ (base weights, plus optional adapters
$\Delta$) defines $p_\theta(x_t \mid x_{<t})$. The compressed size is approximately

$$
S \;=\; \underbrace{|\mathrm{header}|}_{\text{constant}} \;+\; \underbrace{|\Delta|}_{\text{adapters, quantized \& coded}} \;+\; \underbrace{\frac{1}{8}\sum_{t=1}^{n} -\log_2 p_{\theta}(x_t \mid x_{<t})}_{\text{payload}} .
$$

Overfitting $\Delta$ to the file reduces the third term and increases the second. The encoder evaluates $S$
exactly (by running the actual coder) for each candidate and keeps the minimum, including the candidate $\Delta=\varnothing$
and a raw-storage fallback, so the output is never larger than the raw input plus a 4-byte header.

Probabilities are converted to integer frequencies with a total of $2^{22}$, every byte receiving frequency at least 1.
This bounds the minimum cost per byte at about $9\times10^{-5}$ bits, a negligible floor. The range coder is a 64-bit,
carry-propagating coder in the style of LZMA [5]; it was verified on randomized symbol streams (unit test) and on every
benchmark output.

### 3.2 Base network

The predictor is a multilayer perceptron over *input slots*, each of which looks up a 16-dimensional embedding:

* 12 **context slots**: the previous 12 bytes (a start-of-file token pads the beginning);
* 13 **predictor slots**: the byte proposed by each adaptive predictor (or "none");
* 13 **confidence slots**: a bucketed confidence for each predictor.

The 38 embeddings are concatenated (608 inputs) and passed through two ReLU layers of 384 units and a 256-way output
layer. In addition, each predictor adds a learned scalar bias to the logit of the byte it proposes, indexed by its
confidence bucket. The base model has 543,128 parameters (2.17 MB in `f32`).

**Training.** The base model is trained with Adam [13] (cosine learning-rate decay, initial rate $3\times10^{-3}$,
batch 512, 20,000 steps, samples drawn uniformly with replacement) on a corpus of 1,802 files totalling 46.0 MB
(Section 4.2). Gradients are computed by a hand-derived backward pass, validated against finite differences in unit tests.

**Efficient inference.** With the base frozen, the first layer is a sum of precomputed table rows (one per input slot).
Layers two and three are computed column-wise, skipping zero ReLU activations. Matrix kernels use an AVX2 path when
available.

### 3.3 Adaptive history predictors

Thirteen predictors are updated from the bytes already coded, and therefore cost no side information:

* **Hashed context predictors** for the last 1, 2, 3, 4, 5, 6, 8 and 12 bytes; the current word prefix; the current
  word prefix combined with the previous word; the two bytes preceding the last byte (a sparse context); and the byte
  above in the previous line combined with the previous byte.
  Each maps a hash of its context to the *last byte seen in that context* and a count of how many consecutive times it
  repeated; the count (capped at 15) is its confidence.
* A **match model** that follows the most recent earlier occurrence of the last 5 bytes (verified by direct comparison up
  to 400 bytes) and proposes the byte that followed it; its confidence is a bucket of the match length.

All predictor state is integer arithmetic, so it is exactly reproducible. Predictor tables are sized from the file
length, which the decoder knows from the header.

### 3.4 Low-rank adapters and their search

For a layer with weights $W$ and input $x$, the adapted output is $Wx + B(Ax)$ with $A\in\mathbb{R}^{r\times d_{in}}$,
$B\in\mathbb{R}^{d_{out}\times r}$. $A$ is initialised uniformly in $\pm 1/\sqrt{d_{in}}$ and $B$ at zero. Adapters may
be attached to any subset of the three dense layers. Only the adapters are trained (Adam, cosine decay, learning rate
$5\times10^{-3}$, batch 128, 15 epochs over the file in our benchmark). For a rank-2 adapter on all three layers there are
4,800 parameters; on the output layer only, 1,280.

The encoder searches over rank $\in\{1,2\}$, layer subset $\in\{\text{output only},\ \text{all three}\}$ and quantization
width $\in\{4,5,6\}$ bits, plus the base-only candidate, and keeps the smallest result.

### 3.5 Quantization and file format

Each adapter tensor is quantized symmetrically and uniformly with a per-tensor scale (stored as `f32`). The quantized
integers are entropy-coded with two adaptive order-0 models (one for the $A$-type, one for the $B$-type tensors). The
encoder codes the payload using the *dequantized* adapters, the exact values the decoder will see.
A file holds: magic and mode, a 32-bit fingerprint of the base model (decoding with a different base is refused), the
length, rank, bit-width, layer mask, the tensor scales, the adapter stream, and the payload.

### 3.6 Determinism

Decoding is correct only if the decoder computes the encoder's probabilities *exactly*. We therefore (i) fix the
association order of every floating-point reduction (8 independent accumulators with a fixed final reduction, identical
in the SSE2 and AVX2 paths), (ii) implement `exp` with only addition, multiplication, `floor` and bit manipulation,
(iii) use no fused multiply-add and no fast-math, (iv) run decoding single-threaded, and (v) make all predictor state
integer. We verified that incremental predictor computation equals the batch computation used in training, and that every
benchmark file round-trips. **We have not tested decoding on a machine different from the one that encoded**, so
cross-machine exactness is by construction, not by experiment.

---

## 4. Experimental Setup

### 4.1 Hardware and software

Intel Core i7-8700 (6 cores, 12 threads), 32 GB RAM, Windows 10, Rust 1.100.1. Baselines: gzip 1.13, bzip2 1.0.8,
xz 5.6.4, zstd 1.5.7. Baselines were run at their strongest standard settings (`gzip -9`, `bzip2 -9`, `xz -9e`,
`zstd -19 --ultra`).

### 4.2 Data

**Training corpus.** Text-like files found on the author's computer (Python and JavaScript sources, C/C++ headers,
XML, HTML, Perl modules, Markdown, JSON, CSS, CSV, shell scripts and plain text), 3–300 KB each, sampled at random
subject to per-type size quotas, with files byte-identical (MD5) to any test file removed. The byte budget truncated the
corpus to the first 1,802 files, 46,000,000 bytes.

**Test set.** 19 files that are not in the training set: 18 sampled at random from the same population (15–90 KB each,
at most two per file extension), plus a concatenation of the project's own Rust sources at an earlier stage (56 KB), a
language absent from the training corpus. They comprise Python (2), JavaScript (2), HTML (2), XML (2), C headers (2),
JSON (2), plain text (2), Markdown, Perl, CSV, and Rust. One file, `16.cs`, has a misleading extension: it is Czech-language
text in a single-byte, non-UTF-8 encoding that we did not identify. Total size 760,833 bytes. A separate 778,112-byte
minified JavaScript file was used as a "large file" test.

**Provenance caveat.** The files were drawn from software installed on the author's computer and cannot be redistributed;
the exact benchmark is therefore not reproducible by others. The scripts in the repository run on any directory.

### 4.3 Protocol

Each file was compressed, decompressed, and compared byte-for-byte with the original; any mismatch would be marked as
a failure (none occurred). Reported figures are single runs. Training uses fixed seeds; we did not repeat training with
different seeds and therefore cannot report variance.

### 4.4 Baselines and fairness

The Lorapack base model (2.17 MB, trained on 46 MB) is a prior available to both parties and is **not charged** to the
compressed size. gzip, bzip2, xz and plain zstd have no comparable prior. To provide a baseline that also uses a shared
prior, we trained a zstd dictionary on the same training files (`zstd --train`). The trainer produced a 473 KB dictionary,
about one fifth the size of our base model, so this baseline is also not size-matched.

---

## 5. Results

### 5.1 Main comparison

**Table 1.** Total compressed size over the 19 test files (761 KB). Lower is better.

| Compressor | Total bytes | Mean per-file ratio | Total vs. gzip |
|---|---:|---:|---:|
| gzip -9 | 168,363 | 5.41 | – |
| bzip2 -9 | 157,247 | 5.70 | −6.6% |
| xz -9e | 156,492 | 5.81 | −7.0% |
| zstd -19 --ultra | 156,799 | 5.85 | −6.9% |
| zstd -19 + trained dictionary (473 KB) | 141,975 | 6.77 | −15.7% |
| Lorapack, base model only | 124,895 | 7.93 | −25.8% |
| Lorapack, base + per-file LoRA | 122,051 | 7.97 | −27.5% |

Relative to the strongest baseline in the table (zstd with dictionary), the full system is 14.0% smaller in total;
relative to `xz -9e`, 22.0%. Lorapack is the smallest on 18 of 19 files. Per-file results are in Appendix A.

### 5.2 The contribution of per-file adapters

Selecting the best adapter configuration per file reduces the total from 124,895 to 122,051 bytes (−2,844 bytes,
−2.3%). The adapters were selected for 7 of the 19 files; for the other 12 the base model alone was smallest or tied.

This aggregate hides a concentrated effect. On `16.cs`, the out-of-distribution text, the base model alone is
*worse than every baseline* (11,294 bytes), and adapters reduce it by 2,279 bytes to 9,015 (−20.2%), which is
**about 80% of the total gain**. Excluding that file, adapters reduce the remaining 18 files from 113,601 to 113,036 bytes
(−0.5%). Even after adaptation, `16.cs` remains larger than the output of gzip (8,975), bzip2 (8,419), xz (8,608), zstd
(8,645) and zstd with dictionary (8,576).

### 5.3 A large file

**Table 2.** One 778,112-byte minified JavaScript file.

| Compressor | Bytes |
|---|---:|
| gzip -9 | 155,508 |
| bzip2 -9 | 123,326 |
| xz -9e | 120,844 |
| zstd -19 --ultra | 123,866 |
| zstd -19 + dictionary | 121,358 |
| Lorapack, base model only | 100,348 |
| Lorapack, base + LoRA | 96,179 |

Here adapters reduce the base-model output by 4.2%, larger than on the small files, consistent with their cost being
amortised over more payload. This is a single file, so we do not draw a quantitative trend from it. The full system is
38.1% smaller than gzip and 20.4% smaller than xz on this file.

### 5.4 Cost of the adapters

Adapter size is a first-order effect on small files. Table 3 lists every candidate the encoder evaluated for `16.cs`
(raw log: `bench/results/candidates_16cs.txt`).

**Table 3.** Candidates for `16.cs` (25,762 bytes). "Layers" is the set of adapted layers; sizes in bytes.

| Rank | Layers | Bits | Adapters | Payload | Total |
|---:|---|---:|---:|---:|---:|
| – | none (base only) | – | 0 | 11,294 | 11,294 |
| 1 | output only | 4 | 251 | 9,585 | 9,836 |
| 1 | output only | 6 | 423 | 9,172 | 9,595 |
| **1** | **all three** | **4** | **1,012** | **8,003** | **9,015** |
| 1 | all three | 5 | 1,353 | 7,681 | 9,034 |
| 2 | output only | 4 | 468 | 11,317 | 11,785 |
| 2 | output only | 6 | 810 | 8,582 | 9,392 |
| 2 | all three | 4 | 1,865 | 7,565 | 9,430 |
| 2 | all three | 6 | 3,184 | 6,982 | 10,166 |

The search evaluated 13 candidates (base only plus 12 adapter configurations); the table shows 9 of them. None of the omitted rows is smaller than 9,015.
The best payload (6,982 bytes, rank 2, all layers, 6 bits) belongs to the candidate with the largest adapters and has
a worse total than the winner by 1,151 bytes. At 4 bits, the rank-2 output-only adapters give a payload (11,317 bytes) that is larger than the entire base-only
output (11,294 bytes), so coarse quantization can erase the gain, and even reverse it. This is why the encoder treats adapters as a search problem rather than
a default, and why the selected configuration varies per file.

### 5.5 Speed

Decoding is sequential and was measured single-threaded: 0.24–0.75 s for the 19–72 KB test files and 7.6–9.0 s for the
778 KB file, i.e. roughly 80–100 KB/s including model loading. Compression without adapters takes about as long as
decoding. Compression with the full adapter search took 14.6–56.5 s per test file and 126 s for the large file, using
all 12 threads. For reference, the baselines are orders of magnitude faster; we did not time them.

### 5.6 Development history (anecdotal)

The final system is the result of several iterations that were not run as controlled ablations. An early prototype
(a 256-input MLP over the previous 16 bytes, with no adaptive predictors, trained for 1,500 steps on 8 MB of text
from the Rust toolchain's documentation directory, mostly licence texts) compressed a 44,239-byte source file to
18,854 bytes, worse than gzip (12,687) and xz (12,028). An intermediate model (6 predictors, 256 hidden units, 15 MB
corpus, 6,000 steps) produced 134,513 bytes on the 19-file test set. The final model produced 124,895 bytes. These
steps changed several things at once (predictor set, width, corpus size, training length); **we did not isolate which
change was responsible for which improvement, and in particular we did not run an ablation of the adaptive predictors.**

---

## 6. Discussion

**What the data support.** On text-like data resembling its training distribution, a small shared model that combines
a neural mixer with adaptive history predictors compresses substantially better than general-purpose tools, even when
the baseline is given a trained dictionary. Per-file LoRA adaptation, the original motivation, gives a measurable but small
additional gain on this data, concentrated in files that differ from the training distribution and in larger files.

**Why the adapter gain is small here.** A plausible explanation, which we did not test, is that the adaptive predictors
already capture much of the file-specific structure at no side cost, leaving less for the adapters to add than they
would against a purely static base model. The ablation that would test this (disabling the predictors and re-measuring
the adapter gain) was not run.

**When adapters should pay.** Adapter cost is roughly fixed for a given configuration (hundreds to a few thousand
bytes), whereas the savings scale with file length and with distribution shift. This predicts that adapters become more
attractive on large files and files unlike the training data, which agrees with the two cases we observed but is based on
few observations.

**The shared model is a real cost.** A shared prior is only an advantage if it is distributed once and reused. Its
size does not appear in our output sizes; for a single small file, a 2.2 MB model dwarfs the file. The comparison in
Table 1 is therefore a comparison of *compressors given a shared prior* against compressors given none or a smaller one.

**Speed.** The method is sequential at decoding time and orders of magnitude slower than DEFLATE, which limits its
applicability to settings where size matters far more than time.

---

## 7. Limitations and Threats to Validity

1. **No validation set.** Design decisions (predictor set, model width, training length, adapter search space) were made
   while observing results on the same 19 files. The reported numbers are likely optimistic.
2. **Test set provenance.** Test files are drawn from the same machine and largely the same kinds of software as the
   training files. Exact duplicates were removed by hash, but near-duplicates (for instance, other versions of the same
   library) may remain. Results on data from a different distribution are unmeasured.
3. **Narrow data types.** Only text-like data was evaluated. Binary formats, images and already-compressed data were not.
4. **Single runs, no variance.** One training run and one measurement per configuration.
5. **Missing baselines.** Context-mixing compressors (PAQ family, `cmix`) and NNCP were not run; we expect them to be
   strong and make no claim of state-of-the-art performance.
6. **Unequal priors.** The base model (2.17 MB) is larger than the zstd dictionary (473 KB), and neither is charged to the output.
7. **No cross-machine test.** Determinism is designed for but was only exercised on one machine.
8. **No ablations** isolating the predictors, the network, or the training-set size.

---

## 8. Conclusion

We implemented and evaluated a lossless compressor in which a sender overfits low-rank adapters to a file on top of a
shared base model and pays for the adapters in the output. On our held-out text-like files the system's output was 27.5%
smaller than `gzip -9` and 14.0% smaller than `zstd -19` with a trained dictionary, but most of that margin comes from the
shared base model and its adaptive predictors, not from the per-file adapters, which contributed 2.3% overall and 0.5%
excluding one out-of-distribution file. The evidence is limited by the absence of a validation set, by a single-machine
benchmark, and by the unaccounted size of the shared model. Natural next steps are the predictor ablation, evaluation
on data from a different distribution, a cross-machine determinism test, and comparison with context-mixing compressors.

---

## Reproducibility and Data Availability

Source code, the benchmark script and the raw benchmark outputs are in the accompanying repository
(`src/`, `bench/`, `bench/results/`). The test and training files and the trained base model are not included because
they were drawn from software installed on a private machine. To reproduce the pipeline on other data, train a base
model with `lorapack train-base`, then run `bench/bench.sh`; the configuration used here is given in Sections 3.2 and 3.4.

## Use of AI Assistance

The implementation and the drafting of this manuscript were carried out with the assistance of an AI model (Claude,
Anthropic). The author directed the project and is responsible for its content; all reported measurements are from
the benchmark outputs saved in the repository.

## References

[1] C. E. Shannon, "A mathematical theory of communication," *Bell System Technical Journal*, 27(3):379–423, 1948.

[2] J. Ziv and A. Lempel, "A universal algorithm for sequential data compression," *IEEE Transactions on Information Theory*, 23(3):337–343, 1977.

[3] P. Deutsch, "DEFLATE Compressed Data Format Specification version 1.3," RFC 1951, 1996.

[4] I. H. Witten, R. M. Neal and J. G. Cleary, "Arithmetic coding for data compression," *Communications of the ACM*, 30(6):520–540, 1987.

[5] G. N. N. Martin, "Range encoding: an algorithm for removing redundancy from a digitised message," Video and Data Recording Conference, Southampton, 1979.

[6] M. Mahoney, "Adaptive weighing of context models for lossless data compression," Florida Institute of Technology Technical Report CS-2005-16, 2005.

[7] F. Bellard, "Lossless data compression with neural networks," 2019 (NNCP). https://bellard.org/nncp/

[8] G. Delétang et al., "Language modeling is compression," in *International Conference on Learning Representations (ICLR)*, 2024. arXiv:2309.10668.

[9] E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," in *ICLR*, 2022. arXiv:2106.09685.

[10] E. Dupont, A. Goliński, M. Alizadeh, Y. W. Teh and A. Doucet, "COIN: COmpression with Implicit Neural representations," arXiv:2103.03123, 2021.

[11] B. Krause, E. Kahembwe, I. Murray and S. Renals, "Dynamic evaluation of neural sequence models," in *International Conference on Machine Learning (ICML)*, 2018.

[12] Y. Collet and M. Kucherawy, "Zstandard compression and the 'application/zstd' media type," RFC 8878, 2021.

[13] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *ICLR*, 2015. arXiv:1412.6980.

---

## Appendix A. Per-file results

Sizes in bytes. "LP base" = Lorapack without adapters; "LP +LoRA" = best candidate from the adapter search
(which includes the base-only candidate). All round trips verified. Raw outputs: `bench/results/`.

| File | Type | Raw | gzip -9 | bzip2 -9 | xz -9e | zstd -19 | zstd+dict | LP base | LP +LoRA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01.py | Python | 45,448 | 10,306 | 9,730 | 9,660 | 9,819 | 8,949 | 6,937 | 6,937 |
| 02.py | Python | 24,598 | 4,791 | 4,579 | 4,596 | 4,567 | 3,986 | 3,258 | 3,258 |
| 03.js | JavaScript | 69,245 | 14,460 | 13,692 | 13,436 | 13,602 | 12,152 | 10,424 | 10,400 |
| 04.html | HTML | 54,531 | 7,521 | 6,443 | 5,908 | 6,293 | 4,423 | 4,349 | 4,322 |
| 05.xml | XML | 20,221 | 2,698 | 2,716 | 2,568 | 2,607 | 2,204 | 1,711 | 1,711 |
| 06.h | C header | 28,767 | 6,079 | 5,726 | 5,532 | 5,737 | 5,024 | 4,006 | 4,006 |
| 07.js | JavaScript | 59,097 | 14,854 | 14,084 | 14,056 | 14,228 | 12,922 | 11,819 | 11,635 |
| 08.h | C header | 19,617 | 5,578 | 5,405 | 5,432 | 5,383 | 4,643 | 3,784 | 3,784 |
| 09.xml | XML | 71,711 | 6,870 | 6,077 | 6,400 | 6,342 | 5,558 | 4,374 | 4,374 |
| 10.json | JSON | 47,782 | 2,500 | 2,561 | 2,384 | 2,213 | 1,971 | 1,685 | 1,685 |
| 11.txt | Plain text | 51,543 | 13,732 | 12,791 | 13,012 | 13,076 | 12,635 | 10,714 | 10,544 |
| 12.html | HTML | 22,928 | 4,534 | 4,690 | 4,360 | 4,367 | 2,926 | 2,904 | 2,904 |
| 13.json | JSON | 28,806 | 8,936 | 8,291 | 8,584 | 8,591 | 8,193 | 7,061 | 6,987 |
| 14.txt | Plain text | 22,223 | 6,233 | 5,417 | 5,796 | 5,987 | 5,337 | 4,098 | 4,098 |
| 15.md | Markdown | 21,874 | 6,313 | 6,132 | 6,164 | 6,089 | 5,308 | 4,293 | 4,293 |
| 16.cs | Czech text, legacy encoding | 25,762 | 8,975 | 8,419 | 8,608 | 8,645 | 8,576 | 11,294 | 9,015 |
| 17.pm | Perl | 28,569 | 8,946 | 8,460 | 8,592 | 8,590 | 7,198 | 5,974 | 5,974 |
| 18.csv | CSV | 61,732 | 19,292 | 17,624 | 16,672 | 15,785 | 15,708 | 14,032 | 14,032 |
| 99_ourcode.rs | Rust | 56,379 | 15,745 | 14,410 | 14,732 | 14,878 | 14,262 | 12,178 | 12,092 |
| **Total** | | **760,833** | **168,363** | **157,247** | **156,492** | **156,799** | **141,975** | **124,895** | **122,051** |

On `12.html` the margin over zstd with dictionary is 22 bytes (2,904 vs. 2,926); on `04.html` it is 101 bytes.

## Appendix B. Configuration used for the reported results

| Item | Value |
|---|---|
| Context slots / embedding dim / hidden units | 12 / 16 / 384 |
| Adaptive predictors | 13 (8 hashed orders, word, word+previous word, sparse, column-above, match) |
| Base parameters | 543,128 (2,172,528 bytes with 16-byte header) |
| Base training | Adam, lr 3e-3 with cosine decay to 5%, batch 512, 20,000 steps, 46,000,000 bytes, about 592 s |
| Adapter training | Adam, lr 5e-3 with cosine decay, batch 128, 15 epochs (large file: batch 256, 8 epochs) |
| Adapter search (test set) | rank {1,2} × layers {output only, all three} × bits {4,5,6}, plus base-only |
| Adapter search (large file) | rank 2 × layers {output only, all three} × bits {5,6}, plus base-only |
| Coder | 64-bit range coder, frequency total 2^22, minimum symbol frequency 1 |
