//! Integer-only base model: int8 weights, int32 accumulation, integer requantisation, integer
//! probability tables. Every operation is an integer operation, so the result is identical on every CPU and, with the matching
//! kernels (tools/q8_gpu.py on the `legacy` branch), on every GPU. There is no floating point anywhere between the tokens and the range coder.
//!
//! Network (as src/model.rs, trained by tools/qat_train.py):
//!   z1 = b1 + sum over the 38 input slots of T[slot][token]          (T = W1_slot * E[token], int32, built at load)
//!   h1 = clamp((z1 * M1[o] + 2^29) >> 30, 0, 127)
//!   z2 = b2 + W2 h1 ; h2 = clamp((z2 * M2[o] + 2^29) >> 30, 0, 127)
//!   lg = (b_o + Wo h2) * Mo[c] + 2^29 >> 30, plus wb[m][bucket] on each predictor's proposed byte   (logits in units of 2^-5 nat)
//! Probabilities: w[c] = EXP[max_logit - lg[c]] (table in the model file, 0 beyond its end), freq[c] = 1 + w[c] * (2^22 - 256) / sum(w).
//! All products are formed in i64, shifts are arithmetic.

use crate::ckpt::{Ckpt, Reader, Snapshot};
use crate::codec::{crc32, get_varint, put_varint};
use crate::pred::{precompute, unpack, Predictors, NB, NONE, NP};
use crate::rc::{Decoder, Encoder};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

pub const MAGIC: &[u8; 4] = b"NCQ1";
const VOCAB: usize = 257;
const PAD: u16 = 256;
pub const TOT: u32 = 1 << 22;

pub struct Q8 {
    pub k: usize,
    pub d: usize,
    pub h: usize,
    pub emb: Vec<i8>,
    pub pemb: Vec<i8>,
    pub bemb: Vec<i8>,
    pub w1: Vec<i8>,
    pub m1: Vec<i32>,
    pub b1: Vec<i32>,
    pub w2: Vec<i8>,
    pub m2: Vec<i32>,
    pub b2: Vec<i32>,
    pub wo: Vec<i8>,
    pub mo: Vec<i32>,
    pub bo: Vec<i32>,
    pub wb: Vec<i32>,
    pub exp: Vec<u32>,
    tbl: Vec<i32>,
    w2t: Vec<i8>,
    wot: Vec<i8>,
    fp: u32,
}


/// z[o] += w[o] * a for all o (a in 0..=127, w int8): the inner loop of the sparse matrix-vector products.
#[inline(always)]
fn axpy_impl(z: &mut [i32], w: &[i8], a: i32) {
    for (zz, &ww) in z.iter_mut().zip(w) {
        *zz += ww as i32 * a;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_avx2(z: &mut [i32], w: &[i8], a: i32) {
    axpy_impl(z, w, a)
}

fn use_avx2() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    #[cfg(target_arch = "x86_64")]
    {
        *F.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::env::var_os("LORAPACK_NO_AVX2").is_none())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = &F;
        false
    }
}

#[inline]
fn axpy(z: &mut [i32], w: &[i8], a: i32, avx: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx {
            unsafe { return axpy_avx2(z, w, a) }
        }
    }
    let _ = avx;
    axpy_impl(z, w, a)
}

#[inline]
pub fn requant(z: i32, m: i32) -> i32 {
    ((z as i64 * m as i64 + (1i64 << 29)) >> 30) as i32
}

/// A network computed with integers only: the block coder below works with any of them.
pub trait IntModel: Sync {
    /// Buffers and, for a recurrent network, the state; a fresh one starts every block.
    type State: Snapshot;
    fn state(&self) -> Self::State;
    /// Number of context bytes passed to `logits`.
    fn context_len(&self) -> usize;
    /// Logits (units of 2^-5 nat) of the next byte; `tok` = the context bytes (most recent first, PAD before the start),
    /// `feats` = predictor outputs.
    fn logits<'a>(&self, s: &'a mut Self::State, tok: &[u16], feats: &[u16]) -> &'a [i32];
    /// exp(-d / 32) * 2^24 for d = 0, 1, ...
    fn exp_table(&self) -> &[u32];
    fn fingerprint(&self) -> u32;
}

impl IntModel for Q8 {
    type State = Q8Scratch;
    fn state(&self) -> Q8Scratch {
        Q8Scratch::new(self.h)
    }
    fn context_len(&self) -> usize {
        self.k
    }
    fn logits<'a>(&self, s: &'a mut Q8Scratch, tok: &[u16], feats: &[u16]) -> &'a [i32] {
        self.forward(s, tok, feats);
        &s.lg
    }
    fn exp_table(&self) -> &[u32] {
        &self.exp
    }
    fn fingerprint(&self) -> u32 {
        self.fp
    }
}

/// Integer cumulative frequencies from logits; returns the total.
pub fn cum_freqs(exp: &[u32], lg: &[i32], cum: &mut [u32; 257]) -> u32 {
    let mx = *lg.iter().max().unwrap();
    let mut sum = 0u64;
    let mut w = [0u32; 256];
    for c in 0..256 {
        let d = (mx - lg[c]) as usize;
        w[c] = if d < exp.len() { exp[d] } else { 0 };
        sum += w[c] as u64;
    }
    cum[0] = 0;
    for c in 0..256 {
        cum[c + 1] = cum[c] + 1 + (w[c] as u64 * (TOT as u64 - 256) / sum) as u32;
    }
    cum[256]
}

impl Q8 {
    pub fn slots(&self) -> usize {
        self.k + 2 * NP
    }
    pub fn in1(&self) -> usize {
        self.slots() * self.d
    }

    fn finish(mut self) -> Q8 {
        let (h, d, in1) = (self.h, self.d, self.in1());
        let slots = self.slots();
        // layer-1 tables: row (slot, token) = W1[:, slot*d..(slot+1)*d] . E[token]
        let rows = (self.k + NP) * VOCAB + NP * NB;
        let mut t = vec![0i32; rows * h];
        for s in 0..slots {
            let (nt, row0) = if s < self.k + NP { (VOCAB, s * VOCAB) } else { (NB, (self.k + NP) * VOCAB + (s - self.k - NP) * NB) };
            for tok in 0..nt {
                let e: &[i8] = if s < self.k {
                    &self.emb[tok * d..(tok + 1) * d]
                } else if s < self.k + NP {
                    let m = s - self.k;
                    &self.pemb[(m * VOCAB + tok) * d..(m * VOCAB + tok + 1) * d]
                } else {
                    let m = s - self.k - NP;
                    &self.bemb[(m * NB + tok) * d..(m * NB + tok + 1) * d]
                };
                let row = &mut t[(row0 + tok) * h..(row0 + tok + 1) * h];
                for o in 0..h {
                    let w = &self.w1[o * in1 + s * d..o * in1 + (s + 1) * d];
                    let mut a = 0i32;
                    for j in 0..d {
                        a += w[j] as i32 * e[j] as i32;
                    }
                    row[o] = a;
                }
            }
        }
        self.tbl = t;
        let tr = |w: &[i8], rows: usize, cols: usize| {
            let mut o = vec![0i8; w.len()];
            for r in 0..rows {
                for c in 0..cols {
                    o[c * rows + r] = w[r * cols + c];
                }
            }
            o
        };
        self.w2t = tr(&self.w2, h, h);
        self.wot = tr(&self.wo, 256, h);
        let mut hsh: u32 = 0x811c9dc5;
        for v in [self.k, self.d, self.h] {
            hsh = (hsh ^ v as u32).wrapping_mul(16777619);
        }
        for v in self.emb.iter().chain(&self.pemb).chain(&self.bemb).chain(&self.w1).chain(&self.w2).chain(&self.wo) {
            hsh = (hsh ^ (*v as u8 as u32)).wrapping_mul(16777619);
        }
        for v in self.m1.iter().chain(&self.b1).chain(&self.m2).chain(&self.b2).chain(&self.mo).chain(&self.bo).chain(&self.wb) {
            hsh = (hsh ^ *v as u32).wrapping_mul(16777619);
        }
        self.fp = hsh;
        self
    }

    pub fn load(path: &str) -> Result<Q8, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if b.len() < 44 || &b[..4] != MAGIC {
            return Err("not an NCQ1 integer model".into());
        }
        let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (ver, k, d, h, shift, frac, expn, expbits) = (u(0), u(1), u(2), u(3), u(4), u(5), u(6), u(7));
        if ver != 1 || shift != 30 || frac != 5 || expbits != 24 {
            return Err("unsupported NCQ1 parameters".into());
        }
        let mut pos = 4 + 32 + 4; // + the activation scale (informational)
        let in1 = (k + 2 * NP) * d;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
            let s = b.get(*pos..*pos + n).ok_or("truncated model")?;
            *pos += n;
            Ok(s)
        };
        let i8s = |s: &[u8]| s.iter().map(|&x| x as i8).collect::<Vec<i8>>();
        let i32s = |s: &[u8]| s.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<i32>>();
        let emb = i8s(take(&mut pos, VOCAB * d)?);
        let pemb = i8s(take(&mut pos, NP * VOCAB * d)?);
        let bemb = i8s(take(&mut pos, NP * NB * d)?);
        let w1 = i8s(take(&mut pos, h * in1)?);
        let m1 = i32s(take(&mut pos, 4 * h)?);
        let b1 = i32s(take(&mut pos, 4 * h)?);
        let w2 = i8s(take(&mut pos, h * h)?);
        let m2 = i32s(take(&mut pos, 4 * h)?);
        let b2 = i32s(take(&mut pos, 4 * h)?);
        let wo = i8s(take(&mut pos, 256 * h)?);
        let mo = i32s(take(&mut pos, 4 * 256)?);
        let bo = i32s(take(&mut pos, 4 * 256)?);
        let wb = i32s(take(&mut pos, 4 * NP * NB)?);
        let exp = take(&mut pos, 4 * expn)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        if pos != b.len() {
            return Err("model size mismatch".into());
        }
        Ok(Q8 { k, d, h, emb, pemb, bemb, w1, m1, b1, w2, m2, b2, wo, mo, bo, wb, exp, tbl: vec![], w2t: vec![], wot: vec![], fp: 0 }.finish())
    }

    /// Small random model for tests.
    pub fn test_model(k: usize, d: usize, h: usize, seed: u64) -> Q8 {
        let mut s = seed | 1;
        let mut rnd = move |m: i64| -> i64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % (2 * m as u64 + 1)) as i64 - m
        };
        let in1 = (k + 2 * NP) * d;
        let mut v8 = |n: usize, m: i64| (0..n).map(|_| rnd(m) as i8).collect::<Vec<i8>>();
        let emb = v8(VOCAB * d, 60);
        let pemb = v8(NP * VOCAB * d, 60);
        let bemb = v8(NP * NB * d, 60);
        let w1 = v8(h * in1, 30);
        let w2 = v8(h * h, 20);
        let wo = v8(256 * h, 20);
        let mut r2 = |n: usize, m: i64| (0..n).map(|_| rnd(m) as i32).collect::<Vec<i32>>();
        let m1 = vec![1 << 17; h];
        let m2 = vec![1 << 16; h];
        let mo = vec![1 << 18; 256];
        let b1 = r2(h, 500);
        let b2 = r2(h, 500);
        let bo = r2(256, 500);
        let wb = r2(NP * NB, 40);
        let exp = (0..768).map(|dd| (16777216.0 * (-(dd as f64) / 32.0).exp()).round() as u32).collect();
        Q8 { k, d, h, emb, pemb, bemb, w1, m1, b1, w2, m2, b2, wo, mo, bo, wb, exp, tbl: vec![], w2t: vec![], wot: vec![], fp: 0 }.finish()
    }

    /// Logits (units of 2^-5 nat) for one byte; `tok` = the k context bytes (most recent first, PAD before the start), `feats` = predictor outputs.
    pub fn forward(&self, s: &mut Q8Scratch, tok: &[u16], feats: &[u16]) {
        let h = self.h;
        let (k, slots) = (self.k, self.slots());
        debug_assert_eq!(tok.len(), k);
        s.z.copy_from_slice(&self.b1);
        let add = |row: usize, z: &mut [i32]| {
            for (a, b) in z.iter_mut().zip(&self.tbl[row * h..(row + 1) * h]) {
                *a += *b;
            }
        };
        for si in 0..slots {
            let row = if si < k {
                si * VOCAB + tok[si] as usize
            } else if si < k + NP {
                let (e, _) = unpack(feats[si - k]);
                si * VOCAB + e as usize
            } else {
                let (_, b) = unpack(feats[si - k - NP]);
                (k + NP) * VOCAB + (si - k - NP) * NB + b as usize
            };
            add(row, &mut s.z);
        }
        for o in 0..h {
            s.h1[o] = requant(s.z[o], self.m1[o]).clamp(0, 127) as u8;
        }
        s.z.copy_from_slice(&self.b2);
        let avx = use_avx2();
        for kk in 0..h {
            let a = s.h1[kk] as i32;
            if a != 0 {
                axpy(&mut s.z, &self.w2t[kk * h..(kk + 1) * h], a, avx);
            }
        }
        for o in 0..h {
            s.h2[o] = requant(s.z[o], self.m2[o]).clamp(0, 127) as u8;
        }
        s.zo.copy_from_slice(&self.bo);
        for kk in 0..h {
            let a = s.h2[kk] as i32;
            if a != 0 {
                axpy(&mut s.zo, &self.wot[kk * 256..(kk + 1) * 256], a, avx);
            }
        }
        for c in 0..256 {
            s.lg[c] = requant(s.zo[c], self.mo[c]);
        }
        for m in 0..NP {
            let (e, b) = unpack(feats[m]);
            if e != NONE {
                s.lg[e as usize] += self.wb[m * NB + b as usize];
            }
        }
    }
}


// ------------------------------------------------------------------------------------------------
// Escape: a fixed-share mixture of the network and an adaptive order-0 model, in integer arithmetic only (so that the CPU and the
// GPU agree bit for bit). The weight of the network is `wm` (units of 2^-16); probabilities are in units of 2^-24.
pub const ESC_W: u64 = 1 << 16;
const ESC_SHARE_SHIFT: u32 = 10; // fixed share alpha = 2^-10 per byte
const ESC_PRIOR_SHIFT: u32 = 6; // initial weight of the order-0 model: 2^-6
const ESC_INC: u32 = 16;
pub const MAX_BLOCK: usize = 1 << 26; // keeps the order-0 counts inside u32

pub struct Escape {
    counts: [u32; 256],
    n: u64,
    wm: u64,
}

impl Escape {
    pub fn new() -> Escape {
        Escape { counts: [1; 256], n: 256, wm: ESC_W - (ESC_W >> ESC_PRIOR_SHIFT) }
    }

    /// Mixed cumulative frequencies from the network's (cum_in, total_in); returns the total (<= TOT).
    pub fn mix(&self, cum_in: &[u32; 257], total_in: u32, out: &mut [u32; 257]) -> u32 {
        let (wm, wq) = (self.wm, ESC_W - self.wm);
        let ti = total_in as u64;
        out[0] = 0;
        for i in 0..256 {
            let pm = (((cum_in[i + 1] - cum_in[i]) as u64) << 24) / ti;
            let q = ((self.counts[i] as u64) << 24) / self.n;
            let p = (wm * pm + wq * q) >> 16;
            out[i + 1] = out[i] + 1 + ((p * (TOT as u64 - 256)) >> 24) as u32;
        }
        out[256]
    }

    pub fn update(&mut self, b: usize, cum_in: &[u32; 257], total_in: u32) {
        let pm = (((cum_in[b + 1] - cum_in[b]) as u64) << 24) / total_in as u64;
        let q = ((self.counts[b] as u64) << 24) / self.n;
        let a = self.wm * pm;
        let c = (ESC_W - self.wm) * q;
        let w = (a << 16) / (a + c);
        self.wm = w - (w >> ESC_SHARE_SHIFT) + (ESC_W >> (ESC_SHARE_SHIFT + 1));
        self.counts[b] += ESC_INC;
        self.n += ESC_INC as u64;
    }
}

impl Snapshot for Escape {
    fn save(&self, out: &mut Vec<u8>) {
        self.counts.iter().for_each(|v| v.save(out));
        self.n.save(out);
        self.wm.save(out);
    }
    fn load(&mut self, r: &mut Reader) {
        self.counts.iter_mut().for_each(|v| v.load(r));
        self.n.load(r);
        self.wm.load(r);
    }
}

/// Nothing carries over from byte to byte.
impl Snapshot for Q8Scratch {
    fn save(&self, _out: &mut Vec<u8>) {}
    fn load(&mut self, _r: &mut Reader) {}
}

pub struct Q8Scratch {
    z: Vec<i32>,
    h1: Vec<u8>,
    h2: Vec<u8>,
    zo: Vec<i32>,
    pub lg: Vec<i32>,
}

impl Q8Scratch {
    pub fn new(h: usize) -> Q8Scratch {
        Q8Scratch { z: vec![0; h], h1: vec![0; h], h2: vec![0; h], zo: vec![0; 256], lg: vec![0; 256] }
    }
}

pub(crate) fn context(data: &[u8], t: usize, k: usize, out: &mut [u16]) {
    for i in 0..k {
        out[i] = if t > i { data[t - 1 - i] as u16 } else { PAD };
    }
}

/// Code one block (independent predictors, no state shared with other blocks).
pub fn encode_block<M: IntModel>(m: &M, data: &[u8]) -> Vec<u8> {
    encode_block_ck(m, data, None).expect("only a checkpoint can stop a run")
}

/// `encode_block` with checkpoints; None if the checkpoint stopped the run.
pub fn encode_block_ck<M: IntModel>(m: &M, data: &[u8], mut ck: Option<&mut Ckpt>) -> Option<Vec<u8>> {
    let mut s = m.state();
    let mut ctx = vec![0u16; m.context_len()];
    let mut feats = [0u16; NP];
    let mut pr = Predictors::new(data.len());
    let (mut cum, mut cum2) = ([0u32; 257], [0u32; 257]);
    let mut esc = Escape::new();
    let mut e = Encoder::new();
    let start = ck.as_ref().map_or(0, |c| c.resume(&mut [&mut s, &mut pr, &mut esc, &mut e]));
    for t in start..data.len() {
        pr.predict(&data[..t], &mut feats);
        context(data, t, m.context_len(), &mut ctx);
        let total = cum_freqs(m.exp_table(), m.logits(&mut s, &ctx, &feats), &mut cum);
        let total2 = esc.mix(&cum, total, &mut cum2);
        let b = data[t] as usize;
        e.encode(cum2[b], cum2[b + 1] - cum2[b], total2);
        esc.update(b, &cum, total);
        pr.update(&data[..t + 1]);
        if ck.as_mut().is_some_and(|c| c.tick(t + 1, &[&s, &pr, &esc, &e])) {
            return None;
        }
    }
    Some(e.finish())
}

pub fn decode_block<M: IntModel>(m: &M, payload: &[u8], n: usize) -> Vec<u8> {
    decode_block_ck(m, payload, n, None).expect("only a checkpoint can stop a run")
}

/// `decode_block` with checkpoints; None if the checkpoint stopped the run.
pub fn decode_block_ck<M: IntModel>(m: &M, payload: &[u8], n: usize, mut ck: Option<&mut Ckpt>) -> Option<Vec<u8>> {
    let mut s = m.state();
    let mut ctx = vec![0u16; m.context_len()];
    let mut feats = [0u16; NP];
    let mut pr = Predictors::new(n);
    let (mut cum, mut cum2) = ([0u32; 257], [0u32; 257]);
    let mut esc = Escape::new();
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut d = Decoder::new(payload);
    let start = ck.as_ref().map_or(0, |c| c.resume(&mut [&mut s, &mut pr, &mut esc, &mut d, &mut out]));
    for t in start..n {
        pr.predict(&out, &mut feats);
        context(&out, t, m.context_len(), &mut ctx);
        let total = cum_freqs(m.exp_table(), m.logits(&mut s, &ctx, &feats), &mut cum);
        let total2 = esc.mix(&cum, total, &mut cum2);
        let target = d.target(total2);
        let sym = cum2.partition_point(|&c| c <= target) - 1;
        d.consume(cum2[sym], cum2[sym + 1] - cum2[sym]);
        esc.update(sym, &cum, total);
        out.push(sym as u8);
        pr.update(&out);
        if ck.as_mut().is_some_and(|c| c.tick(t + 1, &[&s, &pr, &esc, &d, &out])) {
            return None;
        }
    }
    Some(out)
}

fn block_bounds(n: usize, nblocks: usize) -> Vec<(usize, usize)> {
    let bl = n.div_ceil(nblocks.max(1)).clamp(1, MAX_BLOCK);
    (0..n.div_ceil(bl)).map(|i| (i * bl, ((i + 1) * bl).min(n))).collect()
}

/// Run `f` over the blocks, in parallel when asked.
fn par_blocks<T: Send>(nb: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut out: Vec<Option<T>> = (0..nb).map(|_| None).collect();
    thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.max(1).min(nb.max(1)))
            .map(|_| {
                sc.spawn(|| {
                    let mut r = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= nb {
                            break;
                        }
                        r.push((i, f(i)));
                    }
                    r
                })
            })
            .collect();
        for h in hs {
            for (i, v) in h.join().unwrap() {
                out[i] = Some(v);
            }
        }
    });
    out.into_iter().map(|x| x.unwrap()).collect()
}

/// File: "NCz" | 6 | crc32 | fingerprint | n varint | nblocks varint | per block payload length varint | payloads. Raw fallback = mode 0.
pub fn compress_q8<M: IntModel>(m: &M, data: &[u8], nblocks: usize, threads: usize) -> Vec<u8> {
    let bounds = block_bounds(data.len(), nblocks);
    let payloads = par_blocks(bounds.len(), threads, |i| encode_block(m, &data[bounds[i].0..bounds[i].1]));
    pack_q8(m, data, &payloads)
}

pub fn pack_q8<M: IntModel>(m: &M, data: &[u8], payloads: &[Vec<u8>]) -> Vec<u8> {
    let mut o = b"NCz".to_vec();
    o.push(6);
    o.extend_from_slice(&crc32(data).to_le_bytes());
    o.extend_from_slice(&m.fingerprint().to_le_bytes());
    put_varint(&mut o, data.len() as u64);
    put_varint(&mut o, payloads.len() as u64);
    for p in payloads {
        put_varint(&mut o, p.len() as u64);
    }
    for p in payloads {
        o.extend_from_slice(p);
    }
    if o.len() >= data.len() + 8 {
        let mut r = b"NCz".to_vec();
        r.push(0);
        r.extend_from_slice(&crc32(data).to_le_bytes());
        r.extend_from_slice(data);
        return r;
    }
    o
}

pub fn decompress_q8<M: IntModel>(m: &M, b: &[u8], threads: usize) -> Result<Vec<u8>, String> {
    decompress_q8_ck(m, b, threads, None).map(|d| d.expect("only a checkpoint can stop a run"))
}

/// `decompress_q8`; a file of one block is decoded with checkpoints if `ck` is given. None if that stopped the run.
pub fn decompress_q8_ck<M: IntModel>(m: &M, b: &[u8], threads: usize, mut ck: Option<&mut Ckpt>) -> Result<Option<Vec<u8>>, String> {
    if b.len() < 8 || &b[..3] != b"NCz" {
        return Err("not an NCz file".into());
    }
    let crc = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let out = match b[3] {
        0 => b[8..].to_vec(),
        6 => {
            let mut pos = 8;
            let fp = u32::from_le_bytes(b.get(pos..pos + 4).ok_or("truncated")?.try_into().unwrap());
            pos += 4;
            if fp != m.fingerprint() {
                return Err("base model mismatch (file was made with a different base model)".into());
            }
            let n = get_varint(b, &mut pos)? as usize;
            let nb = get_varint(b, &mut pos)? as usize;
            let mut lens = Vec::with_capacity(nb);
            for _ in 0..nb {
                lens.push(get_varint(b, &mut pos)? as usize);
            }
            let mut starts = Vec::with_capacity(nb);
            for l in &lens {
                starts.push(pos);
                pos += l;
            }
            if pos > b.len() {
                return Err("truncated payload".into());
            }
            let bounds = block_bounds(n, nb);
            if bounds.len() != nb {
                return Err("bad block count".into());
            }
            if nb == 1 && ck.is_some() {
                match decode_block_ck(m, &b[starts[0]..starts[0] + lens[0]], n, ck.take()) {
                    Some(out) => out,
                    None => return Ok(None),
                }
            } else {
                let parts = par_blocks(nb, threads, |i| decode_block(m, &b[starts[i]..starts[i] + lens[i]], bounds[i].1 - bounds[i].0));
                parts.concat()
            }
        }
        _ => return Err("not an integer-model file".into()),
    };
    if crc32(&out) != crc {
        return Err("checksum mismatch: the decoded data is not the original".into());
    }
    Ok(Some(out))
}

/// Ideal code length (bits) of each file under the integer model, single block; parallel over files.
pub fn evaluate_q8<M: IntModel>(m: &M, files: &[&[u8]]) -> Vec<f64> {
    let next = AtomicUsize::new(0);
    let mut out = vec![0f64; files.len()];
    thread::scope(|sc| {
        let hs: Vec<_> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()))
            .map(|_| {
                sc.spawn(|| {
                    let mut res = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= files.len() {
                            break;
                        }
                        let data = files[i];
                        let feats_all = precompute(data);
                        let mut s = m.state();
                        let mut ctx = vec![0u16; m.context_len()];
                        let mut cum = [0u32; 257];
                        let mut bits = 0f64;
                        for t in 0..data.len() {
                            context(data, t, m.context_len(), &mut ctx);
                            let total = cum_freqs(m.exp_table(), m.logits(&mut s, &ctx, &feats_all[t * NP..(t + 1) * NP]), &mut cum);
                            let b = data[t] as usize;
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

pub fn is_q8_file(path: &str) -> bool {
    std::fs::File::open(path).ok().and_then(|mut f| {
        use std::io::Read;
        let mut m = [0u8; 4];
        f.read_exact(&mut m).ok().map(|_| &m == MAGIC)
    }) == Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_roundtrip_and_are_deterministic() {
        let m = Q8::test_model(4, 4, 24, 7);
        let mut data = Vec::new();
        for i in 0..800 {
            data.extend_from_slice(format!("record {} integer test\n", i % 29).as_bytes());
        }
        for nb in [1usize, 3, 8] {
            let c = compress_q8(&m, &data, nb, 2);
            assert_eq!(decompress_q8(&m, &c, 1).unwrap(), data, "{nb} blocks");
            assert_eq!(compress_q8(&m, &data, nb, 1), c, "threads must not change the output");
        }
        let rnd: Vec<u8> = (0..300u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        assert_eq!(decompress_q8(&m, &compress_q8(&m, &rnd, 2, 1), 1).unwrap(), rnd);
        assert_eq!(decompress_q8(&m, &compress_q8(&m, &[], 1, 1), 1).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn frequencies_are_valid() {
        let m = Q8::test_model(4, 4, 16, 3);
        let mut lg = vec![0i32; 256];
        for (c, v) in lg.iter_mut().enumerate() {
            *v = (c as i32 * 37) % 400 - 200;
        }
        let mut cum = [0u32; 257];
        let total = cum_freqs(&m.exp, &lg, &mut cum);
        assert!(total <= TOT && cum.windows(2).all(|w| w[1] > w[0]));
    }
}
