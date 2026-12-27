//! Integer-only recurrent base model: a stack of gated linear recurrent layers with int8 weights. Trained (with the same
//! rounding simulated in floating point) by tools/train_rec.py; coded with the integer coder of q8.rs, so no floating point
//! is used between the tokens and the range coder and the result is identical on every CPU.
//!
//! All products are int32 sums of int8 x int8, requantised in i64 by `mul(a, m) = (a * m + 2^29) >> 30`.
//!   x  = the 38 slot embeddings (int8)                      s = mul(W_in x, M) + B           (stream: i64, 16 fraction bits)
//!   6 layers:
//!     a = clamp((127 s + 2^17) >> 18, -127, 127)            (the stream clipped to +-4, int8)
//!     p = Wg [a_t, a_t-1]                                    (a_t-1 = 0 at the first byte)
//!     z = SIG[clamp(mul(p_i, Mg) + Bg, -768, 768) + 768]     (sigmoid table, 15 fraction bits)
//!     c = clamp(mul(p_D+i, Mc) + Bc, -2^15, 2^15 - 1)
//!     h += (z (c - h) + 2^14) >> 15                          (the recurrent state, 15 fraction bits)
//!     o = clamp((127 h + 2^14) >> 15, -127, 127)             s += mul(Wo o, M) + B
//!     f = clamp(mul(W1 a(s), M) + B, 0, 127)                 s += mul(W2 f, M) + B
//!   logits = mul(Wout a(s) + Bout, Mout) + predictor biases  (units of 2^-5 nat)
//!
//! Per-file adapters (net.rs, codec.rs) go on the three matrices after the last recurrence: W1 and W2 of the last
//! channel mix and Wout. That part is then evaluated in f32 with the same weights but without the int8 rounding of its
//! activations; everything before it stays integer. Nothing after it feeds the recurrent state, so fitting an adapter
//! needs no back-propagation through time. Without adapters the file is coded by the integer coder alone.

use std::sync::Arc;

use crate::ckpt::{Ckpt, Reader, Snapshot};
use crate::math::{matvec_acc, softmax, sparse_acc};
use crate::mmap::{share, Bytes, Floats, Weights};
use crate::model::{lora_bwd, lora_fwd, Lora};
use crate::net::Net;
use crate::pred::{unpack, Predictors, NB, NONE, NP};
use crate::q8::{compress_q8, context, decompress_q8_ck, encode_block_ck, pack_q8, IntModel};

pub const MAGIC: &[u8; 4] = b"NCR1";
const VOCAB: usize = 257;
const SIG_HALF: i64 = 768;
const EXPN: usize = 768;

struct Layer {
    wg: Weights,
    mg: Vec<i64>,
    bg: Vec<i64>,
    mc: Vec<i64>,
    bc: Vec<i64>,
    wo: Weights,
    mo: Vec<i64>,
    bo: Vec<i64>,
    w1: Weights,
    m1: Vec<i64>,
    b1: Vec<i64>,
    w2: Weights,
    m2: Vec<i64>,
    b2: Vec<i64>,
}

pub struct Rec {
    pub k: usize,
    pub de: usize,
    pub d: usize,
    pub f: usize,
    emb: Weights,
    pemb: Weights,
    bemb: Weights,
    win: Weights,
    mwin: Vec<i64>,
    bwin: Vec<i64>,
    layers: Vec<Layer>,
    wout: Weights,
    mout: Vec<i64>,
    bout: Vec<i64>,
    wb: Vec<i32>,
    sig: Vec<i32>,
    exp: Vec<u32>,
    fp: u32,
    head: Head,
}

/// The adaptable part in floating point. Inputs: x = a(s)/127 (the int8 input of the last channel mix) and the stream
/// s before it in units of 1.
#[derive(Default)]
struct Head {
    /// f x d
    w1: Floats,
    b1: Vec<f32>,
    /// the d x f matrix W2, transposed (f x d) for the sparse product
    w2t: Floats,
    b2: Vec<f32>,
    /// 256 x d
    wout: Floats,
    bout: Vec<f32>,
    wb: Vec<f32>,
}

pub struct RecState {
    x: Vec<i8>,
    s: Vec<i64>,
    /// per layer: the int8 stream of this byte and of the previous one
    g: Vec<Vec<i8>>,
    h: Vec<Vec<i32>>,
    acc: Vec<i32>,
    o: Vec<i8>,
    a: Vec<i8>,
    ff: Vec<i8>,
    lg: Vec<i32>,
}

#[inline]
fn mul(a: i64, m: i64) -> i64 {
    (a * m + (1 << 29)) >> 30
}

// ------------------------------------------------------------------ dot products

fn dot_scalar(w: &[i8], x: &[i8]) -> i32 {
    w.iter().zip(x).map(|(&a, &b)| a as i32 * b as i32).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_avx2(w: &[i8], x: &[i8], out: &mut [i32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let full = n / 32 * 32;
    let ones = _mm256_set1_epi16(1);
    for (r, o) in out.iter_mut().enumerate() {
        let row = &w[r * n..(r + 1) * n];
        let mut sum = _mm256_setzero_si256();
        let mut i = 0;
        while i < full {
            let a = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
            // |x| * (w with the sign of x): pairs are at most 2 * 127 * 127, so the int16 sums cannot saturate
            let p = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(b, a));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(p, ones));
            i += 32;
        }
        let lo = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        let lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0b01_00_11_10));
        let lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0b10_11_00_01));
        *o = _mm_cvtsi128_si32(lo) + dot_scalar(&row[full..], &x[full..]);
    }
}

/// out[r] = sum_c w[r, c] x[c]; all of w and x must lie in -127..=127.
fn matvec(w: &[i8], x: &[i8], out: &mut [i32], avx: bool) {
    debug_assert_eq!(w.len(), x.len() * out.len());
    #[cfg(target_arch = "x86_64")]
    if avx {
        // SAFETY: `avx` is only true when the CPU reports AVX2, and the slice lengths match
        unsafe { return matvec_avx2(w, x, out) }
    }
    let _ = avx;
    let n = x.len();
    for (r, o) in out.iter_mut().enumerate() {
        *o = dot_scalar(&w[r * n..(r + 1) * n], x);
    }
}

fn use_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static F: OnceLock<bool> = OnceLock::new();
        *F.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::env::var_os("LORAPACK_NO_AVX2").is_none())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The stream clipped to +-4 as int8.
fn sat(s: &[i64], out: &mut [i8]) {
    for (o, &v) in out.iter_mut().zip(s) {
        *o = ((v * 127 + (1 << 17)) >> 18).clamp(-127, 127) as i8;
    }
}

/// s += mul(acc, m) + b
fn add_scaled(s: &mut [i64], acc: &[i32], m: &[i64], b: &[i64]) {
    for i in 0..s.len() {
        s[i] += mul(acc[i] as i64, m[i]) + b[i];
    }
}

impl Rec {
    fn slots(&self) -> usize {
        self.k + 2 * NP
    }

    fn set_fingerprint(&mut self) {
        let mut h: u32 = 0x811c9dc5;
        let mut eat = |v: u32| h = (h ^ v).wrapping_mul(16777619);
        for v in [self.k, self.de, self.d, self.f, self.layers.len()] {
            eat(v as u32);
        }
        let weights = [&self.emb, &self.pemb, &self.bemb, &self.win, &self.wout];
        for v in weights.into_iter().chain(self.layers.iter().flat_map(|l| [&l.wg, &l.wo, &l.w1, &l.w2])) {
            v.iter().for_each(|&x| eat(x as u8 as u32));
        }
        let constants = [&self.mwin, &self.bwin, &self.mout, &self.bout];
        let layer = self.layers.iter().flat_map(|l| [&l.mg, &l.bg, &l.mc, &l.bc, &l.mo, &l.bo, &l.m1, &l.b1, &l.m2, &l.b2]);
        for v in constants.into_iter().chain(layer) {
            v.iter().for_each(|&x| {
                eat(x as u32);
                eat((x >> 32) as u32)
            });
        }
        self.wb.iter().chain(&self.sig).for_each(|&x| eat(x as u32));
        self.exp.iter().for_each(|&x| eat(x));
        self.fp = h;
        self.head = self.float_head();
    }

    /// The last channel mix and the output layer in real units: the integer formulas with the roundings left out.
    /// Every entry is a product of an integer by an exact power of two and another integer, rounded once to f32.
    fn float_head(&self) -> Head {
        let (d, f) = (self.d, self.f);
        let y = self.layers.last().expect("at least one layer");
        const Q30: f64 = (1u64 << 30) as f64;
        const Q16: f64 = (1u64 << 16) as f64;
        let w1: Vec<f32> = (0..f * d).map(|i| (y.w1[i] as f64 * y.m1[i / d] as f64 / Q30) as f32).collect();
        let b1 = y.b1.iter().map(|&b| (b as f64 / 127.0) as f32).collect();
        let mut w2t = vec![0f32; d * f];
        for r in 0..d {
            for c in 0..f {
                w2t[c * d + r] = (y.w2[r * f + c] as f64 * 127.0 * y.m2[r] as f64 / (Q30 * Q16)) as f32;
            }
        }
        let b2 = y.b2.iter().map(|&b| (b as f64 / Q16) as f32).collect();
        let wout: Vec<f32> = (0..256 * d).map(|i| (self.wout[i] as f64 * 127.0 * self.mout[i / d] as f64 / (Q30 * 32.0)) as f32).collect();
        let bout = (0..256).map(|c| (self.bout[c] as f64 * self.mout[c] as f64 / (Q30 * 32.0)) as f32).collect();
        let wb = self.wb.iter().map(|&w| w as f32 / 32.0).collect();
        Head { w1: w1.into(), b1, w2t: w2t.into(), b2, wout: wout.into(), bout, wb }
    }

    pub fn load(path: &str) -> Result<Rec, String> {
        let b = Arc::new(Bytes::open(path).map_err(|e| format!("{path}: {e}"))?);
        if b.len() < 36 || &b[..4] != MAGIC {
            return Err("not an NCR1 recurrent model".into());
        }
        let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (ver, k, de, d, f, l, shift, sbits) = (u(0), u(1), u(2), u(3), u(4), u(5), u(6), u(7));
        if ver != 1 || shift != 30 || sbits != 16 || k > 64 || de > 256 || d > 4096 || f > 16384 || l == 0 || l > 64 {
            return Err("unsupported NCR1 parameters".into());
        }
        let mut pos = 36;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let s = b.get(pos..pos + n).ok_or("truncated model")?;
            pos += n;
            Ok(s)
        };
        // int8 weights stay in the file (mmap.rs), everything wider is copied out
        let i8s = |s: &[u8]| Weights::new(&b, s.as_ptr() as usize - b.as_ptr() as usize, s.len());
        let i32s = |s: &[u8]| s.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<i32>>();
        let i64s = |s: &[u8]| s.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<i64>>();
        let emb = i8s(take(VOCAB * de)?);
        let pemb = i8s(take(NP * VOCAB * de)?);
        let bemb = i8s(take(NP * NB * de)?);
        let win = i8s(take(d * (k + 2 * NP) * de)?);
        let mwin = i64s(take(8 * d)?);
        let bwin = i64s(take(8 * d)?);
        let mut layers = Vec::with_capacity(l);
        for _ in 0..l {
            // in the order of the file
            layers.push(Layer {
                wg: i8s(take(4 * d * d)?),
                mg: i64s(take(8 * d)?),
                bg: i64s(take(8 * d)?),
                mc: i64s(take(8 * d)?),
                bc: i64s(take(8 * d)?),
                wo: i8s(take(d * d)?),
                mo: i64s(take(8 * d)?),
                bo: i64s(take(8 * d)?),
                w1: i8s(take(f * d)?),
                m1: i64s(take(8 * f)?),
                b1: i64s(take(8 * f)?),
                w2: i8s(take(d * f)?),
                m2: i64s(take(8 * d)?),
                b2: i64s(take(8 * d)?),
            });
        }
        let wout = i8s(take(256 * d)?);
        let mout = i64s(take(8 * 256)?);
        let bout = i64s(take(8 * 256)?);
        let wb = i32s(take(4 * NP * NB)?);
        let sig = i32s(take(4 * (2 * SIG_HALF as usize + 1))?);
        let exp = take(4 * EXPN)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        if pos != b.len() {
            return Err("model size mismatch".into());
        }
        let mut m = Rec { k, de, d, f, emb, pemb, bemb, win, mwin, bwin, layers, wout, mout, bout, wb, sig, exp, fp: 0, head: Head::default() };
        m.set_fingerprint();
        // for runs that code many files side by side (bench/study.sh)
        if let Some(dir) = std::env::var_os("LORAPACK_SHARE_DIR") {
            let h = &mut m.head;
            share(dir.as_ref(), &format!("head-{:08x}.f32", m.fp), &mut [&mut h.w1, &mut h.w2t, &mut h.wout]);
        }
        Ok(m)
    }

    /// Small random model for tests.
    pub fn test_model(k: usize, de: usize, d: usize, f: usize, l: usize, seed: u64) -> Rec {
        let mut s = seed | 1;
        let mut rnd = move |m: i64| -> i64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % (2 * m as u64 + 1)) as i64 - m
        };
        let mut v8 = |n: usize| (0..n).map(|_| rnd(127) as i8).collect::<Vec<i8>>();
        let (emb, pemb, bemb) = (v8(VOCAB * de), v8(NP * VOCAB * de), v8(NP * NB * de));
        let (win, wout) = (v8(d * (k + 2 * NP) * de), v8(256 * d));
        let weights: Vec<[Vec<i8>; 4]> = (0..l).map(|_| [v8(4 * d * d), v8(d * d), v8(f * d), v8(d * f)]).collect();
        let mut v64 = |n: usize, m: i64| (0..n).map(|_| rnd(m)).collect::<Vec<i64>>();
        let layers = weights
            .into_iter()
            .map(|[wg, wo, w1, w2]| Layer {
                wg: wg.into(),
                mg: vec![1 << 23; d],
                bg: v64(d, 200),
                mc: vec![1 << 29; d],
                bc: v64(d, 9000),
                wo: wo.into(),
                mo: vec![1 << 31; d],
                bo: v64(d, 9000),
                w1: w1.into(),
                m1: vec![1 << 21; f],
                b1: v64(f, 40),
                w2: w2.into(),
                m2: vec![1 << 30; d],
                b2: v64(d, 9000),
            })
            .collect();
        let (bwin, bout) = (v64(d, 9000), v64(256, 500));
        let wb = (0..NP * NB).map(|_| rnd(40) as i32).collect();
        let sig = (-SIG_HALF..=SIG_HALF).map(|i| (32768.0 / (1.0 + (-i as f64 / 64.0).exp())).round() as i32).collect();
        let exp = (0..EXPN).map(|i| (16777216.0 * (-(i as f64) / 32.0).exp()).round() as u32).collect();
        let (emb, pemb, bemb, win, wout) = (emb.into(), pemb.into(), bemb.into(), win.into(), wout.into());
        let mut m = Rec { k, de, d, f, emb, pemb, bemb, win, mwin: vec![1 << 31; d], bwin, layers, wout, mout: vec![1 << 23; 256], bout, wb, sig, exp, fp: 0, head: Head::default() };
        m.set_fingerprint();
        m
    }
}

impl IntModel for Rec {
    type State = RecState;

    fn state(&self) -> RecState {
        let (d, l) = (self.d, self.layers.len());
        RecState {
            x: vec![0; self.slots() * self.de],
            s: vec![0; d],
            g: vec![vec![0; 2 * d]; l],
            h: vec![vec![0; d]; l],
            acc: vec![0; (2 * d).max(self.f).max(256)],
            o: vec![0; d],
            a: vec![0; d],
            ff: vec![0; self.f],
            lg: vec![0; 256],
        }
    }

    fn context_len(&self) -> usize {
        self.k
    }

    fn exp_table(&self) -> &[u32] {
        &self.exp
    }

    fn fingerprint(&self) -> u32 {
        self.fp
    }

    fn logits<'a>(&self, st: &'a mut RecState, tok: &[u16], feats: &[u16]) -> &'a [i32] {
        self.run_trunk(st, tok, feats);
        self.run_head(st, feats);
        &st.lg
    }
}

impl Rec {
    /// Everything up to and including the time mix of the last layer: leaves the stream in `st.s` and the states updated.
    fn run_trunk(&self, st: &mut RecState, tok: &[u16], feats: &[u16]) {
        let (d, de, k, avx) = (self.d, self.de, self.k, use_avx2());
        for slot in 0..self.slots() {
            let (table, row) = if slot < k {
                (&self.emb, tok[slot] as usize)
            } else if slot < k + NP {
                let m = slot - k;
                (&self.pemb, m * VOCAB + unpack(feats[m]).0 as usize)
            } else {
                let m = slot - k - NP;
                (&self.bemb, m * NB + unpack(feats[m]).1 as usize)
            };
            st.x[slot * de..(slot + 1) * de].copy_from_slice(&table[row * de..(row + 1) * de]);
        }
        matvec(&self.win, &st.x, &mut st.acc[..d], avx);
        st.s.copy_from_slice(&self.bwin);
        for i in 0..d {
            st.s[i] += mul(st.acc[i] as i64, self.mwin[i]);
        }
        for (l, y) in self.layers.iter().enumerate() {
            // time mix
            let (g, h) = (&mut st.g[l], &mut st.h[l]);
            sat(&st.s, &mut g[..d]); // g = [this byte's stream, the previous byte's]
            matvec(&y.wg, g, &mut st.acc[..2 * d], avx);
            for i in 0..d {
                let z = self.sig[((mul(st.acc[i] as i64, y.mg[i]) + y.bg[i]).clamp(-SIG_HALF, SIG_HALF) + SIG_HALF) as usize] as i64;
                let c = (mul(st.acc[d + i] as i64, y.mc[i]) + y.bc[i]).clamp(-32768, 32767);
                let v = h[i] as i64;
                h[i] = (v + ((z * (c - v) + (1 << 14)) >> 15)) as i32;
                st.o[i] = ((h[i] * 127 + (1 << 14)) >> 15).clamp(-127, 127) as i8;
            }
            g.copy_within(..d, d); // this byte's stream is the previous one of the next byte
            matvec(&y.wo, &st.o, &mut st.acc[..d], avx);
            add_scaled(&mut st.s, &st.acc[..d], &y.mo, &y.bo);
            if l + 1 < self.layers.len() {
                self.channel_mix(y, st, avx);
            }
        }
    }

    fn channel_mix(&self, y: &Layer, st: &mut RecState, avx: bool) {
        sat(&st.s, &mut st.a);
        matvec(&y.w1, &st.a, &mut st.acc[..self.f], avx);
        for i in 0..self.f {
            st.ff[i] = (mul(st.acc[i] as i64, y.m1[i]) + y.b1[i]).clamp(0, 127) as i8;
        }
        matvec(&y.w2, &st.ff, &mut st.acc[..self.d], avx);
        add_scaled(&mut st.s, &st.acc[..self.d], &y.m2, &y.b2);
    }

    /// The last channel mix and the output layer, in integers.
    fn run_head(&self, st: &mut RecState, feats: &[u16]) {
        let avx = use_avx2();
        self.channel_mix(self.layers.last().expect("at least one layer"), st, avx);
        sat(&st.s, &mut st.a);
        matvec(&self.wout, &st.a, &mut st.acc[..256], avx);
        for c in 0..256 {
            st.lg[c] = mul(st.acc[c] as i64 + self.bout[c], self.mout[c]) as i32;
        }
        for (m, &f) in feats.iter().take(NP).enumerate() {
            let (e, b) = unpack(f);
            if e != NONE {
                st.lg[e as usize] += self.wb[m * NB + b as usize];
            }
        }
    }
}

/// The recurrent state; the other buffers are recomputed for every byte.
impl Snapshot for RecState {
    fn save(&self, out: &mut Vec<u8>) {
        self.g.save(out);
        self.h.save(out);
    }
    fn load(&mut self, r: &mut Reader) {
        self.g.load(r);
        self.h.load(r);
    }
}

impl Snapshot for RecTrunk {
    fn save(&self, out: &mut Vec<u8>) {
        self.state.save(out);
        self.preds.save(out);
    }
    fn load(&mut self, r: &mut Reader) {
        self.state.load(r);
        self.preds.load(r);
    }
}

/// Fixed part of a file being coded with adapters.
pub struct RecTrunk {
    state: RecState,
    preds: Predictors,
    tok: Vec<u16>,
    feats: [u16; NP],
}

pub struct RecWork {
    x1: Vec<f32>,
    z1: Vec<f32>,
    h1: Vec<f32>,
    z2: Vec<f32>,
    x3: Vec<f32>,
    pub lg: Vec<f32>,
    u: [Vec<f32>; 3],
    du: Vec<f32>,
    d1: Vec<f32>,
    d2: Vec<f32>,
    d3: Vec<f32>,
}

/// The record of a byte: the stream before the last channel mix (d values, 16 fraction bits), then the predictor outputs.
impl Net for Rec {
    type Elem = i32;
    type Trunk = RecTrunk;
    type Work = RecWork;

    fn rec_len(&self) -> usize {
        self.d + NP
    }
    fn lora_dims(&self) -> [(usize, usize); 3] {
        [(self.d, self.f), (self.f, self.d), (self.d, 256)]
    }
    fn fingerprint(&self) -> u32 {
        self.fp
    }
    fn trunk(&self, n: usize) -> RecTrunk {
        RecTrunk { state: self.state(), preds: Predictors::new(n), tok: vec![0; self.k], feats: [0; NP] }
    }
    fn step(&self, tr: &mut RecTrunk, hist: &[u8], rec: &mut [i32]) {
        tr.preds.predict(hist, &mut tr.feats);
        context(hist, hist.len(), self.k, &mut tr.tok);
        self.run_trunk(&mut tr.state, &tr.tok, &tr.feats);
        for (r, &s) in rec.iter_mut().zip(&tr.state.s) {
            *r = s.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        for (r, &f) in rec[self.d..].iter_mut().zip(&tr.feats) {
            *r = f as i32;
        }
    }
    fn push(&self, tr: &mut RecTrunk, hist: &[u8]) {
        tr.preds.update(hist);
    }
    fn work(&self, rank: usize) -> RecWork {
        let (d, f, r) = (self.d, self.f, rank.max(1));
        let v = |n: usize| vec![0f32; n];
        RecWork {
            x1: v(d),
            z1: v(f),
            h1: v(f),
            z2: v(d),
            x3: v(d),
            lg: v(256),
            u: [v(r), v(r), v(r)],
            du: v(r),
            d1: v(f),
            d2: v(d),
            d3: v(d),
        }
    }
    fn forward<'a>(&self, lora: Option<&Lora>, rec: &[i32], w: &'a mut RecWork) -> &'a [f32] {
        let (d, h) = (self.d, &self.head);
        for i in 0..d {
            let a = ((rec[i] as i64 * 127 + (1 << 17)) >> 18).clamp(-127, 127);
            w.x1[i] = a as f32 / 127.0;
        }
        w.z1.copy_from_slice(&h.b1);
        matvec_acc(&h.w1, d, &w.x1, &mut w.z1);
        if let Some(l) = lora {
            lora_fwd(l, 0, &w.x1, &mut w.u[0], &mut w.z1);
        }
        for (o, &z) in w.h1.iter_mut().zip(&w.z1) {
            *o = z.clamp(0.0, 1.0);
        }
        for i in 0..d {
            w.z2[i] = rec[i] as f32 / 65536.0 + h.b2[i];
        }
        sparse_acc(&h.w2t, d, &w.h1, &mut w.z2);
        if let Some(l) = lora {
            lora_fwd(l, 1, &w.h1, &mut w.u[1], &mut w.z2);
        }
        for (o, &z) in w.x3.iter_mut().zip(&w.z2) {
            *o = (z * 0.25).clamp(-1.0, 1.0);
        }
        w.lg.copy_from_slice(&h.bout);
        matvec_acc(&h.wout, d, &w.x3, &mut w.lg);
        if let Some(l) = lora {
            lora_fwd(l, 2, &w.x3, &mut w.u[2], &mut w.lg);
        }
        for m in 0..NP {
            let (e, b) = unpack(rec[d + m] as u16);
            if e != NONE {
                w.lg[e as usize] += h.wb[m * NB + b as usize];
            }
        }
        &w.lg
    }
    fn backward(&self, lora: &Lora, _rec: &[i32], target: usize, w: &mut RecWork, g: &mut [f32]) -> f32 {
        let (d, h) = (self.d, &self.head);
        let mut dlg = [0f32; 256];
        dlg.copy_from_slice(&w.lg);
        softmax(&mut dlg);
        let loss = -dlg[target].max(1e-30).ln();
        dlg[target] -= 1.0;
        let need2 = lora.mask & 3 != 0;
        let need1 = lora.mask & 1 != 0;
        if need2 {
            w.d3.fill(0.0);
            crate::math::matvec_t_acc(&h.wout, d, &dlg, &mut w.d3);
        }
        lora_bwd(lora, 2, &w.x3, &w.u[2], &dlg, g, if need2 { Some(&mut w.d3) } else { None }, &mut w.du);
        if !need2 {
            return loss;
        }
        for i in 0..d {
            w.d2[i] = if (w.z2[i] * 0.25).abs() < 1.0 { w.d3[i] * 0.25 } else { 0.0 };
        }
        if need1 {
            w.d1.fill(0.0);
            matvec_acc(&h.w2t, d, &w.d2, &mut w.d1);
        }
        lora_bwd(lora, 1, &w.h1, &w.u[1], &w.d2, g, if need1 { Some(&mut w.d1) } else { None }, &mut w.du);
        if need1 {
            for (dv, &z) in w.d1.iter_mut().zip(&w.z1) {
                if !(z > 0.0 && z < 1.0) {
                    *dv = 0.0;
                }
            }
            lora_bwd(lora, 0, &w.x1, &w.u[0], &w.d1, g, None, &mut w.du);
        }
        loss
    }
    fn base_file(&self, data: &[u8], _recs: &[i32]) -> Vec<u8> {
        compress_q8(self, data, 1, 1)
    }
    fn base_file_ck(&self, data: &[u8], ck: &mut Ckpt) -> Option<Vec<u8>> {
        if data.is_empty() {
            return Some(compress_q8(self, data, 1, 1));
        }
        encode_block_ck(self, data, Some(ck)).map(|p| pack_q8(self, data, &[p]))
    }
    fn decode_base_file(&self, file: &[u8], ck: Option<&mut Ckpt>) -> Result<Option<Vec<u8>>, String> {
        decompress_q8_ck(self, file, 1, ck)
    }
}

pub fn is_rec_file(path: &str) -> bool {
    std::fs::File::open(path).ok().and_then(|mut f| {
        use std::io::Read;
        let mut m = [0u8; 4];
        f.read_exact(&mut m).ok().map(|_| &m == MAGIC)
    }) == Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{candidates, decompress, decompress_ck, one_arm_ck, Adapt, Arm, EncOpts, OnlineCfg};
    use crate::q8::decompress_q8;

    #[test]
    fn roundtrip_with_state() {
        let m = Rec::test_model(4, 4, 40, 72, 2, 9);
        let mut data = Vec::new();
        for i in 0..400 {
            data.extend_from_slice(format!("line {} of a recurrent test\n", i % 17).as_bytes());
        }
        for nb in [1usize, 3] {
            let c = compress_q8(&m, &data, nb, 2);
            assert_eq!(decompress_q8(&m, &c, 1).unwrap(), data, "{nb} blocks");
        }
    }

    /// The float head without adapters is the integer head with the activation rounding left out.
    #[test]
    fn float_head_follows_the_integer_head() {
        let m = Rec::test_model(4, 4, 40, 72, 2, 9);
        let data = b"a float head and an integer head, the same weights".repeat(3);
        let mut tr = m.trunk(data.len());
        let mut rec = vec![0i32; m.rec_len()];
        let mut w = m.work(1);
        let mut st = m.state();
        let mut ctx = vec![0u16; 4];
        let feats = crate::pred::precompute(&data);
        let (mut diff, mut spread) = (0f64, 0f64);
        for t in 0..data.len() {
            m.step(&mut tr, &data[..t], &mut rec);
            context(&data, t, 4, &mut ctx);
            let int: Vec<f64> = m.logits(&mut st, &ctx, &feats[t * NP..(t + 1) * NP]).iter().map(|&v| v as f64 / 32.0).collect();
            let float = m.forward(None, &rec, &mut w);
            let mean: f64 = int.iter().sum::<f64>() / 256.0;
            for c in 0..256 {
                diff += (float[c] as f64 - int[c]).abs();
                spread += (int[c] - mean).abs();
            }
            m.push(&mut tr, &data[..t + 1]);
        }
        assert!(diff < 0.1 * spread, "mean difference {diff}, spread {spread}");
    }

    #[test]
    fn adapter_gradient_matches_finite_differences() {
        let m = Rec::test_model(4, 4, 40, 72, 2, 9);
        let data = b"gradients of the adapters on the head ".repeat(2);
        let recs = crate::net::records(&m, &data);
        let rec = &recs[50 * m.rec_len()..51 * m.rec_len()];
        let mut lora = Lora::random_dims(m.lora_dims(), 2, 7, 5);
        let mut rng = crate::math::Rng(3);
        for v in lora.p.iter_mut() {
            *v += 0.05 * rng.uni();
        }
        let mut w = m.work(2);
        let mut g = vec![0f32; lora.p.len()];
        m.forward(Some(&lora), rec, &mut w);
        m.backward(&lora, rec, 65, &mut w, &mut g);
        let mut loss = |l: &Lora| {
            let mut p = m.forward(Some(l), rec, &mut w).to_vec();
            softmax(&mut p);
            -p[65].ln()
        };
        // the largest gradients of each of the six tensors, where the finite difference is well above the f32 noise
        for (ti, &(off, len)) in lora.tensors().iter().enumerate() {
            let mut idx: Vec<usize> = (off..off + len).collect();
            idx.sort_by(|&a, &b| g[b].abs().total_cmp(&g[a].abs()));
            let mut good = 0;
            for &i in &idx[..8] {
                let mut l = lora.clone();
                let eps = 2e-3;
                l.p[i] += eps;
                let up = loss(&l);
                l.p[i] -= 2.0 * eps;
                let down = loss(&l);
                let num = (up - down) / (2.0 * eps);
                good += ((num - g[i]).abs() <= 0.05 * num.abs().max(g[i].abs()) + 2e-3) as usize;
            }
            assert!(good >= 6, "tensor {ti}: {good} of 8");
        }
    }

    #[test]
    fn every_adapter_arm_roundtrips() {
        let m = Rec::test_model(4, 4, 40, 72, 2, 9);
        let mut data = Vec::new();
        for i in 0..60 {
            data.extend_from_slice(format!("line {} of the test\n", i % 7).as_bytes());
        }
        let o = EncOpts {
            ranks: vec![0, 2],
            masks: vec![7, 4],
            qbits: vec![6],
            epochs: 2,
            batch: 64,
            lr: 5e-3,
            l1: 0.0,
            seed: 0,
            online: vec![OnlineCfg { rank: 2, mask: 7, every: 4, lr: 3e-3 }],
            hybrid: vec![OnlineCfg { rank: 2, mask: 7, every: 8, lr: 1e-3 }],
            rate: 1.0,
            hybrid_fit: None,
            mixed: vec![OnlineCfg { rank: 1, mask: 4, every: 8, lr: 3e-3 }],
            qat: 0,
            verbose: false,
            cache: None,
        };
        let all = candidates(&m, &data, &o);
        for arm in [Arm::Base, Arm::Sent, Arm::Online, Arm::Hybrid, Arm::Mixed] {
            assert!(all.iter().any(|c| c.arm == arm), "{arm:?}");
        }
        for c in &all {
            assert_eq!(decompress(&m, &c.bytes).unwrap(), data, "{}", c.what);
        }
    }

    /// A run stopped in the middle and started again from its checkpoint gives the bytes of an uninterrupted run.
    #[test]
    fn resumed_runs_match_uninterrupted_ones() {
        let m = Rec::test_model(4, 4, 40, 72, 2, 9);
        let mut data = Vec::new();
        for i in 0..90 {
            data.extend_from_slice(format!("line {} of the test\n", i % 7).as_bytes());
        }
        let path = std::env::temp_dir().join(format!("lorapack-ckpt-test-{}", std::process::id()));
        let c = OnlineCfg { rank: 2, mask: 7, every: 8, lr: 1e-2 };
        for how in 0..3 {
            let arm = || [Adapt::None, Adapt::Online(c), Adapt::Mixed(c, 5)].into_iter().nth(how).unwrap();
            let ck = |what: &str, input: &[u8]| Ckpt::new(path.clone(), 3600, what, input);
            let whole = one_arm_ck(&m, &data, arm(), &mut ck("enc", &data)).unwrap();
            let mut first = ck("enc", &data);
            first.stop_at = Some(700);
            assert!(one_arm_ck(&m, &data, arm(), &mut first).is_none());
            assert!(path.exists());
            assert_eq!(one_arm_ck(&m, &data, arm(), &mut ck("enc", &data)).unwrap(), whole);
            let mut first = ck("dec", &whole);
            first.stop_at = Some(700);
            assert!(decompress_ck(&m, &whole, Some(&mut first)).unwrap().is_none());
            assert!(path.exists());
            assert_eq!(decompress_ck(&m, &whole, Some(&mut ck("dec", &whole))).unwrap().unwrap(), data);
            assert_eq!(decompress(&m, &whole).unwrap(), data);
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn avx2_matches_scalar() {
        let mut s = 5u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) % 255) as i64 as i8
        };
        for n in [31usize, 32, 100, 256, 608] {
            // random values and the extremes, where int16 sums are largest
            for extreme in [false, true] {
                let w: Vec<i8> = (0..n * 7).map(|_| if extreme { 127 } else { (rnd() as i32 - 127) as i8 }).collect();
                let x: Vec<i8> = (0..n).map(|i| if extreme { if i % 2 == 0 { 127 } else { -127 } } else { (rnd() as i32 - 127) as i8 }).collect();
                let w: Vec<i8> = w.iter().map(|&v| v.max(-127)).collect();
                let x: Vec<i8> = x.iter().map(|&v| v.max(-127)).collect();
                let mut a = vec![0; 7];
                let mut b = vec![0; 7];
                matvec(&w, &x, &mut a, false);
                matvec(&w, &x, &mut b, use_avx2());
                assert_eq!(a, b, "n = {n}");
            }
        }
    }
}
