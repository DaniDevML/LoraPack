# Long files: what was tried

On long files a statistical compressor learns the file itself and overtakes the shared prior: with the MLP base, PPMd
was ahead on all 12 unseen Silesia files, and with the recurrent base and no adapters it is still ahead on 6 of the
12 when each is cut to its first MiB. This note records what was tried against that. All of it was measured and chosen on validation files;
the Silesia files are test data and were not used.

## Validation files

`bench/prepare_long_val.py` builds them from data that training holds out: the three validation Debian packages (rustc,
the Rust standard library, a font package) and the enwik8 validation pieces. The first 2,000,000 bytes of each are used.

## Method

`examples/longfile.rs` runs the fixed part of the network over a file once, stores what the adapted layers need, and
then tries variants on the stored values. Its figures are ideal code lengths: no range coder and no container, which add
a few dozen bytes. The network distributions include the escape mixture, as in the coder.

## Results

Bits per byte. PPMd is 7-Zip's, on the same 2,000,000 bytes.

| | enwik8 | rustc | Rust library | fonts |
|---|---|---|---|---|
| network alone | 1.268 | 1.680 | 1.240 | 3.460 |
| + adapter on the output layer | 1.266 | 1.568 | 1.160 | 3.376 |
| + the same adapter and a context model | 1.266 | 1.492 | 1.093 | 3.148 |
| + adapter on all layers | 1.283 | 1.473 | 1.090 | 3.265 |
| + adapter on all layers and a context model | 1.279 | 1.416 | 1.049 | 3.095 |
| context model alone | 2.065 | 2.317 | 1.482 | 3.890 |
| PPMd | 2.047 | 2.148 | 1.341 | 3.753 |

Adapters are rank 2 with learning rate 0.003 and a step every 8 bytes where "all layers", rank 1 where "output layer".

**What helps.** Mixing the network with a byte context model that has seen only this file (`src/ppm.rs`, `src/mix.rs`).
The model alone is far behind the network, but it knows exact repeats and record layouts that the network does not, and
a learned mixture takes each where it is better. On the three binary files this removes 5–7% on top of the output-layer
adapter. Adapting all layers rather than the output layer is worth about as much again on rustc and the Rust library,
and is better combined with the context model than instead of it.

**What does not.** On enwik8 nothing gains more than 0.2%, and the adapter on all layers is 1% worse than on the output
layer: the text is close to the training data, and there is little in the file to learn that the prior does not know.

**Smaller choices**, each tried against the others and worth under 2%:

- Geometric mixing of the probabilities beats a linear mixture with a learned weight (rustc 1.498 against 1.553).
- One weight set per length of the longest context seen before; mixer rate 0.002 (0.01 is worse, 0.0005 about equal).
- Context order 7 (5 is 0.1–0.4% worse in the mixture). Discount 0.8 and strength 1 for the context model, which matter
  to the model alone (rustc 2.317 against 2.418 at 0.6 and 0.5) and hardly at all in the mixture (under 0.2%).
- Mixing several adapter settings at once gains 2% more on rustc (1.459 against 1.493, output layer), mostly from the
  rank-2 adapter among them. It would cost a pass per setting, and was not built in.
- Adapter learning rates from 0.001 to 0.01 are within 2% of one another; rank 2 beats rank 1 by 1–2%.

## In the coder

The mixture is container mode 7: `compress --ranks "" --mixed rank:mask:lr:every`, with `mask` 7 for all layers and 4
for the output layer. It needs no floating-point function whose result differs between machines, and can be checkpointed
like the other modes. On a 200,000-byte piece of rustc, mode 7 with all layers gives 22,882 bytes against 24,051 for the
same adapter without the context model (4.9% smaller), and decodes to the original.

On short files there is nothing to learn: on pieces of 20,000 and 30,000 bytes the mode was 1–2% larger than the
adapter alone. It is one more candidate for the encoder, not a replacement.

Its cost over online adaptation is the context model: up to 2^25 nodes of 12 bytes (400 MB) for the longest files, and a
small fraction of the network's time.

## Not yet measured

The mode on the Silesia files, which is the test of whether it closes the gap to PPMd: all four validation files were
already ahead of PPMd without it, so they cannot show that.
