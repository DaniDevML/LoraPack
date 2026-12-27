//! Data-parallel Adam training: full base training, and LoRA-only fine-tuning
//! (the deliberate overfit on the file being compressed).

use crate::codec::{dequantize, quantize};
use crate::net::Net;
use crate::math::Rng;
use crate::model::*;
use crate::pred::{precompute, NP};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

/// Worker threads: one per core, or `LORAPACK_THREADS` (to run many compressions side by side). Results do not
/// depend on it.
pub fn num_threads() -> usize {
    let set = std::env::var("LORAPACK_THREADS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0);
    set.unwrap_or_else(|| thread::available_parallelism().map_or(4, |n| n.get()))
}

/// Items per gradient chunk in the adapter search. A format-independent constant, but changing it changes which
/// adapters the search finds (in the last bits), and so the compressed bytes.
pub const GRAD_CHUNK: usize = 16;

/// Splits `items` into chunks of `chunk`, runs `f` on each (on up to `threads` threads) and adds the gradients
/// and losses up in chunk order. The result depends on `chunk` but not on `threads` or on scheduling, because
/// floating-point sums are always taken in the same order.
pub fn chunked_grad<T: Sync>(
    items: &[T],
    chunk: usize,
    threads: usize,
    glen: usize,
    f: impl Fn(&[T], &mut [f32]) -> f64 + Sync,
) -> (Vec<f32>, f64) {
    let parts: Vec<&[T]> = items.chunks(chunk.max(1)).collect();
    let nt = threads.clamp(1, parts.len().max(1));
    let mut done: Vec<Option<(Vec<f32>, f64)>> = (0..parts.len()).map(|_| None).collect();
    thread::scope(|sc| {
        let hs: Vec<_> = (0..nt)
            .map(|w| {
                let (parts, f) = (&parts, &f);
                sc.spawn(move || {
                    (w..parts.len())
                        .step_by(nt)
                        .map(|i| {
                            let mut g = vec![0f32; glen];
                            let l = f(parts[i], &mut g);
                            (i, g, l)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in hs {
            for (i, g, l) in h.join().unwrap() {
                done[i] = Some((g, l));
            }
        }
    });
    let mut total = vec![0f32; glen];
    let mut loss = 0f64;
    for (g, l) in done.into_iter().flatten() {
        for (a, b) in total.iter_mut().zip(&g) {
            *a += *b;
        }
        loss += l;
    }
    (total, loss)
}

pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    b1t: f32,
    b2t: f32,
}

impl Adam {
    pub fn new(n: usize) -> Adam {
        Adam { m: vec![0.0; n], v: vec![0.0; n], b1t: 1.0, b2t: 1.0 }
    }
    pub fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        // running products rather than powi, whose rounding is not specified
        self.b1t *= B1;
        self.b2t *= B2;
        let c1 = 1.0 - self.b1t;
        let c2 = 1.0 - self.b2t;
        for i in 0..p.len() {
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g[i];
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g[i] * g[i];
            p[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
        }
    }
}

impl Adam {
    /// Moves p[range] towards zero by the step the last Adam update would take against the gradient `slope(p[i])`
    /// (same per-parameter scaling), stopping at zero.
    pub fn shrink(&self, p: &mut [f32], range: std::ops::Range<usize>, lr: f32, slope: impl Fn(f32) -> f32) {
        let c2 = 1.0 - self.b2t;
        for i in range {
            let cut = lr * slope(p[i]) / ((self.v[i] / c2).sqrt() + 1e-8);
            p[i] = if p[i].abs() <= cut { 0.0 } else { p[i] - cut * p[i].signum() };
        }
    }
}

pub fn cosine(step: usize, total: usize, lr: f32) -> f32 {
    let f = step as f64 / total.max(1) as f64;
    lr * (0.05 + 0.95 * 0.5 * (1.0 + cos_pi(f) as f32))
}

/// cos(pi * f) for f in [0, 1], from a Taylor series: the platform's libm cos may differ in the last bit, which
/// would make the adapter search give different bytes on different machines.
fn cos_pi(f: f64) -> f64 {
    let (x, sign) = if f <= 0.5 { (std::f64::consts::PI * f, 1.0) } else { (std::f64::consts::PI * (1.0 - f), -1.0) };
    let x2 = x * x;
    let (mut term, mut sum) = (1.0f64, 1.0f64);
    for k in 1..10 {
        term *= -x2 / ((2 * k - 1) * (2 * k)) as f64;
        sum += term;
    }
    sign * sum
}

/// Sum of base-model gradients and loss (nats) over `items` = (doc, position), one gradient buffer per core.
fn par_grad(base: &Base, items: &[(u32, u32)], docs: &[Doc], nthreads: usize) -> (Vec<f32>, f64) {
    chunked_grad(items, items.len().div_ceil(nthreads), nthreads, base.p.len(), |part, g| {
        let mut s = Scratch::new(base.cfg, 1);
        let mut ctx = vec![0u16; base.cfg.slots()];
        let mut l = 0f64;
        for &(di, t) in part {
            let doc = &docs[di as usize];
            let tt = t as usize;
            make_tokens(&doc.bytes, tt, base.cfg.k, &doc.feats[tt * NP..], &mut ctx);
            l += backward(base, None, &ctx, doc.bytes[tt] as usize, &mut s, Some(&mut *g), None) as f64;
        }
        l
    })
}

/// Ideal code length in bits of every document under `base` (no adapters): what the arithmetic coder
/// produces up to a few bytes of overhead, without running it. Forward passes only, parallel over documents.
pub fn evaluate(base: &Base, docs: &[Doc]) -> Vec<f64> {
    let next = AtomicUsize::new(0);
    let mut out = vec![0f64; docs.len()];
    thread::scope(|sc| {
        let hs: Vec<_> = (0..num_threads())
            .map(|_| {
                sc.spawn(|| {
                    let mut s = Scratch::new(base.cfg, 1);
                    let mut ctx = vec![0u16; base.cfg.slots()];
                    let mut cum = [0u32; 257];
                    let mut res = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= docs.len() {
                            break;
                        }
                        let d = &docs[i];
                        let mut bits = 0f64;
                        for t in 0..d.bytes.len() {
                            make_tokens(&d.bytes, t, base.cfg.k, &d.feats[t * NP..], &mut ctx);
                            forward(base, None, &ctx, &mut s);
                            let total = cum_freqs(&s.lg, &mut cum);
                            let b = d.bytes[t] as usize;
                            bits += (total as f64 / (cum[b + 1] - cum[b]) as f64).log2();
                        }
                        res.push((i, bits));
                    }
                    res
                })
            })
            .collect();
        for h in hs {
            for (i, b) in h.join().unwrap() {
                out[i] = b;
            }
        }
    });
    out
}

pub struct BaseOpts {
    pub cfg: Config,
    pub steps: usize,
    pub batch: usize,
    pub lr: f32,
    pub seed: u64,
    /// print validation bits/byte every this many steps (0 = only at the end)
    pub eval_every: usize,
}

/// Train the general-purpose base model on a corpus of documents. `val` is only reported, never trained on.
pub fn train_base(docs: &[Doc], val: &[Doc], o: &BaseOpts) -> Base {
    let mut base = Base::random(o.cfg, o.seed);
    let mut idx: Vec<(u32, u32)> = Vec::new();
    for (di, d) in docs.iter().enumerate() {
        for t in 0..d.bytes.len() {
            idx.push((di as u32, t as u32));
        }
    }
    assert!(!idx.is_empty(), "empty corpus");
    let mut rng = Rng(o.seed ^ 0x9e3779b97f4a7c15);
    let mut adam = Adam::new(base.p.len());
    let nt = num_threads();
    let t0 = Instant::now();
    let (mut acc, mut cnt) = (0f64, 0usize);
    for step in 0..o.steps {
        let batch: Vec<(u32, u32)> = (0..o.batch).map(|_| idx[rng.below(idx.len())]).collect();
        let (mut g, l) = par_grad(&base, &batch, docs, nt);
        let inv = 1.0 / o.batch as f32;
        for v in g.iter_mut() {
            *v *= inv;
        }
        adam.step(&mut base.p, &g, cosine(step, o.steps, o.lr));
        acc += l;
        cnt += o.batch;
        if (step + 1) % 100 == 0 || step + 1 == o.steps {
            eprintln!(
                "step {:>6}/{}  {:.3} bits/byte  {:.0}s",
                step + 1,
                o.steps,
                acc / cnt as f64 / std::f64::consts::LN_2,
                t0.elapsed().as_secs_f32()
            );
            acc = 0.0;
            cnt = 0;
        }
        if !val.is_empty() && o.eval_every > 0 && (step + 1) % o.eval_every == 0 && step + 1 != o.steps {
            let bits: f64 = evaluate(&base, val).iter().sum();
            let n: usize = val.iter().map(|d| d.bytes.len()).sum();
            eprintln!("  validation {:.4} bits/byte after {} steps", bits / n as f64, step + 1);
        }
    }
    base.build_table();
    base
}

pub struct TuneOpts {
    pub rank: usize,
    pub mask: u8,
    pub epochs: usize,
    pub batch: usize,
    pub lr: f32,
    pub l1: f32,
    pub seed: u64,
    pub verbose: bool,
    /// weight of the rate term (0 = fit the data only): the estimated cost of transmitting the adapter is added to
    /// the code length being minimised; 1 weighs a bit of adapter like a bit of payload
    pub rate: f32,
    /// quantization-aware fit for this many bits (0 = off): in the second half of training the gradient is taken at
    /// the quantized adapter and applied to the full-precision one
    pub qat: u8,
}

/// The rate term, applied after the Adam step as a proximal (shrinking) step, which yields exact zeros. The cost
/// of sending a weight w under the adaptive coder is modelled as 2 ln(1 + |w|/d) nats (zero is cheapest, large
/// values grow slowly), with d = 1/(8 sqrt(inputs of the layer)), an eighth of the initial range of A. `scale` =
/// weight of the term / number of bytes, because the data gradient is an average over bytes and the adapter is sent
/// once. A weight stays at zero unless the data gradient on it exceeds the slope of its cost there.
fn shrink_for_rate(adam: &Adam, p: &mut [f32], lora: &Lora, lr: f32, scale: f32) {
    for (ti, &(off, len)) in lora.tensors().iter().enumerate() {
        let d = 1.0 / (8.0 * (lora.dims[ti / 2].0 as f32).sqrt());
        adam.shrink(p, off..off + len, lr, |w| scale * 2.0 / (d + w.abs()));
    }
}

/// Sum of the adapter gradients and of the loss (nats) over the byte positions in `items`. The split into chunks is
/// fixed, so the result does not depend on the number of cores.
fn adapter_grad<N: Net>(net: &N, lora: &Lora, recs: &[N::Elem], data: &[u8], items: &[u32], nthreads: usize) -> (Vec<f32>, f64) {
    let width = net.rec_len();
    chunked_grad(items, GRAD_CHUNK, nthreads, lora.p.len(), |part, g| {
        let mut w = net.work(lora.rank);
        let mut l = 0f64;
        for &t in part {
            let t = t as usize;
            let rec = &recs[t * width..(t + 1) * width];
            net.forward(Some(lora), rec, &mut w);
            l += net.backward(lora, rec, data[t] as usize, &mut w, g) as f64;
        }
        l
    })
}

/// Overfit LoRA adapters (base frozen) to `data`. Returns the adapters (f32).
/// `recs` are the records of `net::records(net, data)`.
pub fn finetune<N: Net>(net: &N, data: &[u8], recs: &[N::Elem], o: &TuneOpts) -> Lora {
    let dims = net.lora_dims();
    let mut lora = Lora::random_dims(dims, o.rank, o.mask, o.seed);
    let mut idx: Vec<u32> = (0..data.len() as u32).collect();
    let batch = o.batch.min(idx.len()).max(1);
    let steps_per_epoch = idx.len().div_ceil(batch);
    let total = steps_per_epoch * o.epochs;
    let mut rng = Rng(o.seed ^ 0xdeadbeefcafe);
    let mut adam = Adam::new(lora.p.len());
    let nt = num_threads();
    let mut step = 0;
    let t0 = Instant::now();
    for ep in 0..o.epochs {
        for i in (1..idx.len()).rev() {
            idx.swap(i, rng.below(i + 1));
        }
        let mut eloss = 0f64;
        for b in idx.chunks(batch) {
            let quantized = (o.qat > 0 && 2 * step >= total).then(|| dequantize(dims, &quantize(&lora, o.qat)));
            let (mut g, l) = adapter_grad(net, quantized.as_ref().unwrap_or(&lora), recs, data, b, nt);
            let inv = 1.0 / b.len() as f32;
            for (gv, &pv) in g.iter_mut().zip(&lora.p) {
                *gv = *gv * inv + o.l1 * pv.signum() * (pv != 0.0) as i32 as f32;
            }
            let mut p = std::mem::take(&mut lora.p);
            let lr = cosine(step, total, o.lr);
            adam.step(&mut p, &g, lr);
            if o.rate > 0.0 {
                shrink_for_rate(&adam, &mut p, &lora, lr, o.rate / data.len() as f32);
            }
            lora.p = p;
            step += 1;
            eloss += l;
        }
        if o.verbose && (ep % 5 == 4 || ep + 1 == o.epochs) {
            eprintln!(
                "  rank {} mask {} epoch {:>3}/{}  {:.3} bits/byte  {:.1}s",
                o.rank,
                o.mask,
                ep + 1,
                o.epochs,
                eloss / data.len() as f64 / std::f64::consts::LN_2,
                t0.elapsed().as_secs_f32()
            );
        }
    }
    lora
}

/// A training document with its precomputed adaptive-predictor features.
pub struct Doc {
    pub bytes: Vec<u8>,
    pub feats: Vec<u16>,
}

impl Doc {
    pub fn new(bytes: Vec<u8>) -> Doc {
        let feats = precompute(&bytes);
        Doc { bytes, feats }
    }
}

/// Build docs in parallel.
pub fn make_docs(raw: Vec<Vec<u8>>) -> Vec<Doc> {
    let nt = num_threads();
    let n = raw.len();
    let chunk = n.div_ceil(nt).max(1);
    let mut out: Vec<Doc> = Vec::with_capacity(n);
    thread::scope(|sc| {
        let hs: Vec<_> = raw
            .chunks(chunk)
            .map(|part| sc.spawn(move || part.iter().map(|b| Doc::new(b.clone())).collect::<Vec<_>>()))
            .collect();
        for h in hs {
            out.extend(h.join().unwrap());
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cos_pi_matches_cos() {
        for i in 0..=1000 {
            let f = i as f64 / 1000.0;
            assert!((cos_pi(f) - (std::f64::consts::PI * f).cos()).abs() < 1e-12, "{f}");
        }
    }

    #[test]
    fn adapter_gradient_is_independent_of_the_thread_count() {
        let cfg = Config { k: 3, d: 4, h: 16 };
        let mut base = Base::random(cfg, 7);
        base.build_table();
        let mut lora = Lora::random(cfg, 2, 7, 5);
        let mut rng = Rng(3);
        for v in lora.p.iter_mut() {
            *v += 0.3 * rng.uni();
        }
        let doc = b"the quick brown fox jumps over the lazy dog. ".repeat(8);
        let recs = crate::net::records(&base, &doc);
        let items: Vec<u32> = (0..256).map(|t| (t * 7 % 360) as u32).collect();
        let bits = |n| {
            let (g, l) = adapter_grad(&base, &lora, &recs, &doc, &items, n);
            (g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), l.to_bits())
        };
        let one = bits(1);
        for n in [2, 3, 5, 12, 64] {
            assert!(bits(n) == one, "{n} threads");
        }
    }
}
