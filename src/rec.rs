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

use crate::pred::{unpack, NB, NONE, NP};
use crate::q8::IntModel;

pub const MAGIC: &[u8; 4] = b"NCR1";
const VOCAB: usize = 257;
const SIG_HALF: i64 = 768;
const EXPN: usize = 768;

#[derive(Default)]
struct Layer {
    wg: Vec<i8>,
    mg: Vec<i64>,
    bg: Vec<i64>,
    mc: Vec<i64>,
    bc: Vec<i64>,
    wo: Vec<i8>,
    mo: Vec<i64>,
    bo: Vec<i64>,
    w1: Vec<i8>,
    m1: Vec<i64>,
    b1: Vec<i64>,
    w2: Vec<i8>,
    m2: Vec<i64>,
    b2: Vec<i64>,
}

pub struct Rec {
    pub k: usize,
    pub de: usize,
    pub d: usize,
    pub f: usize,
    emb: Vec<i8>,
    pemb: Vec<i8>,
    bemb: Vec<i8>,
    win: Vec<i8>,
    mwin: Vec<i64>,
    bwin: Vec<i64>,
    layers: Vec<Layer>,
    wout: Vec<i8>,
    mout: Vec<i64>,
    bout: Vec<i64>,
    wb: Vec<i32>,
    sig: Vec<i32>,
    exp: Vec<u32>,
    fp: u32,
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
    }

    pub fn load(path: &str) -> Result<Rec, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if b.len() < 36 || &b[..4] != MAGIC {
            return Err("not an NCR1 recurrent model".into());
        }
        let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (ver, k, de, d, f, l, shift, sbits) = (u(0), u(1), u(2), u(3), u(4), u(5), u(6), u(7));
        if ver != 1 || shift != 30 || sbits != 16 || k > 64 || de > 256 || d > 4096 || f > 16384 || l > 64 {
            return Err("unsupported NCR1 parameters".into());
        }
        let mut pos = 36;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let s = b.get(pos..pos + n).ok_or("truncated model")?;
            pos += n;
            Ok(s)
        };
        let i8s = |s: &[u8]| s.iter().map(|&x| x as i8).collect::<Vec<i8>>();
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
            let mut y = Layer { wg: i8s(take(4 * d * d)?), ..Layer::default() };
            y.mg = i64s(take(8 * d)?);
            y.bg = i64s(take(8 * d)?);
            y.mc = i64s(take(8 * d)?);
            y.bc = i64s(take(8 * d)?);
            y.wo = i8s(take(d * d)?);
            y.mo = i64s(take(8 * d)?);
            y.bo = i64s(take(8 * d)?);
            y.w1 = i8s(take(f * d)?);
            y.m1 = i64s(take(8 * f)?);
            y.b1 = i64s(take(8 * f)?);
            y.w2 = i8s(take(d * f)?);
            y.m2 = i64s(take(8 * d)?);
            y.b2 = i64s(take(8 * d)?);
            layers.push(y);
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
        let mut m = Rec { k, de, d, f, emb, pemb, bemb, win, mwin, bwin, layers, wout, mout, bout, wb, sig, exp, fp: 0 };
        m.set_fingerprint();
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
                wg,
                mg: vec![1 << 23; d],
                bg: v64(d, 200),
                mc: vec![1 << 29; d],
                bc: v64(d, 9000),
                wo,
                mo: vec![1 << 31; d],
                bo: v64(d, 9000),
                w1,
                m1: vec![1 << 21; f],
                b1: v64(f, 40),
                w2,
                m2: vec![1 << 30; d],
                b2: v64(d, 9000),
            })
            .collect();
        let (bwin, bout) = (v64(d, 9000), v64(256, 500));
        let wb = (0..NP * NB).map(|_| rnd(40) as i32).collect();
        let sig = (-SIG_HALF..=SIG_HALF).map(|i| (32768.0 / (1.0 + (-i as f64 / 64.0).exp())).round() as i32).collect();
        let exp = (0..EXPN).map(|i| (16777216.0 * (-(i as f64) / 32.0).exp()).round() as u32).collect();
        let mut m = Rec { k, de, d, f, emb, pemb, bemb, win, mwin: vec![1 << 31; d], bwin, layers, wout, mout: vec![1 << 23; 256], bout, wb, sig, exp, fp: 0 };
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
            // channel mix
            sat(&st.s, &mut st.a);
            matvec(&y.w1, &st.a, &mut st.acc[..self.f], avx);
            for i in 0..self.f {
                st.ff[i] = (mul(st.acc[i] as i64, y.m1[i]) + y.b1[i]).clamp(0, 127) as i8;
            }
            matvec(&y.w2, &st.ff, &mut st.acc[..d], avx);
            add_scaled(&mut st.s, &st.acc[..d], &y.m2, &y.b2);
        }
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
        &st.lg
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
    use crate::q8::{compress_q8, decompress_q8};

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
