//! Data-parallel Adam training: full base training, and LoRA-only fine-tuning
//! (the deliberate overfit on the file being compressed).

use crate::math::Rng;
use crate::model::*;
use crate::pred::{precompute, NP};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

pub fn num_threads() -> usize {
    thread::available_parallelism().map_or(4, |n| n.get())
}

pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Adam {
    pub fn new(n: usize) -> Adam {
        Adam { m: vec![0.0; n], v: vec![0.0; n], t: 0 }
    }
    pub fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        self.t += 1;
        let c1 = 1.0 - B1.powi(self.t);
        let c2 = 1.0 - B2.powi(self.t);
        for i in 0..p.len() {
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g[i];
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g[i] * g[i];
            p[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
        }
    }
}

pub fn cosine(step: usize, total: usize, lr: f32) -> f32 {
    let f = step as f32 / total.max(1) as f32;
    lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * f).cos()))
}

/// Sum of gradients and loss (nats) over `items` = (doc, position).
fn par_grad(
    base: &Base,
    lora: Option<&Lora>,
    want_base: bool,
    items: &[(u32, u32)],
    docs: &[Doc],
    nthreads: usize,
) -> (Vec<f32>, f64) {
    let glen = if want_base { base.p.len() } else { lora.unwrap().p.len() };
    let rank = lora.map_or(1, |l| l.rank);
    let chunk = items.len().div_ceil(nthreads).max(1);
    let mut total = vec![0f32; glen];
    let mut loss = 0f64;
    thread::scope(|sc| {
        let hs: Vec<_> = items
            .chunks(chunk)
            .map(|part| {
                sc.spawn(move || {
                    let mut s = Scratch::new(base.cfg, rank);
                    let mut g = vec![0f32; glen];
                    let mut ctx = vec![0u16; base.cfg.slots()];
                    let mut l = 0f64;
                    for &(di, t) in part {
                        let doc = &docs[di as usize];
                        let tt = t as usize;
                        make_tokens(&doc.bytes, tt, base.cfg.k, &doc.feats[tt * NP..], &mut ctx);
                        let tgt = doc.bytes[tt] as usize;
                        l += if want_base {
                            backward(base, None, &ctx, tgt, &mut s, Some(&mut g), None)
                        } else {
                            backward(base, lora, &ctx, tgt, &mut s, None, Some(&mut g))
                        } as f64;
                    }
                    (g, l)
                })
            })
            .collect();
        for h in hs {
            let (g, l) = h.join().unwrap();
            for (a, b) in total.iter_mut().zip(&g) {
                *a += *b;
            }
            loss += l;
        }
    });
    (total, loss)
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
        let (mut g, l) = par_grad(&base, None, true, &batch, docs, nt);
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
}

/// Overfit LoRA adapters (base frozen) to `data`. Returns the adapters (f32).
pub fn finetune(base: &Base, data: &[u8], o: &TuneOpts) -> Lora {
    let mut lora = Lora::random(base.cfg, o.rank, o.mask, o.seed);
    let docs = vec![Doc::new(data.to_vec())];
    let mut idx: Vec<(u32, u32)> = (0..data.len() as u32).map(|t| (0, t)).collect();
    let batch = o.batch.min(idx.len()).max(1);
    let steps_per_epoch = idx.len().div_ceil(batch);
    let total = steps_per_epoch * o.epochs;
    let mut rng = Rng(o.seed ^ 0xdeadbeefcafe);
    let mut adam = Adam::new(lora.p.len());
    let nt = num_threads().min(batch.div_ceil(16)).max(1);
    let mut step = 0;
    let t0 = Instant::now();
    for ep in 0..o.epochs {
        for i in (1..idx.len()).rev() {
            idx.swap(i, rng.below(i + 1));
        }
        let mut eloss = 0f64;
        for b in idx.chunks(batch) {
            let (mut g, l) = par_grad(base, Some(&lora), false, b, &docs, nt);
            let inv = 1.0 / b.len() as f32;
            for (gv, &pv) in g.iter_mut().zip(&lora.p) {
                *gv = *gv * inv + o.l1 * pv.signum() * (pv != 0.0) as i32 as f32;
            }
            let mut p = std::mem::take(&mut lora.p);
            adam.step(&mut p, &g, cosine(step, total, o.lr));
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
