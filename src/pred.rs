//! Adaptive history predictors (pure integer, so bit-exact everywhere).
//!
//! They learn from the bytes already coded, so they cost no side information.
//! Each predictor proposes one byte plus a confidence bucket; the network
//! (model.rs) takes those as inputs and as direct logit biases.
//!
//! A context predictor hashes some view of the history (last n bytes, current
//! word, the byte above in the previous line, ...) into a table holding
//! "last byte seen in this context" and how many times in a row it repeated.
//! The last predictor is a long-range match model (LZ77-like pointer).

use crate::ckpt::{Reader, Snapshot};

pub const ORDERS: [usize; 8] = [1, 2, 3, 4, 5, 6, 8, 12];
const N_ORD: usize = ORDERS.len();
// extra context kinds after the orders
const WORD: usize = N_ORD;
const WORD2: usize = N_ORD + 1;
const SPARSE: usize = N_ORD + 2;
const ABOVE: usize = N_ORD + 3;
const N_CTX: usize = N_ORD + 4;
pub const NP: usize = N_CTX + 1; // + match model
pub const NB: usize = 24; // confidence buckets (0 = no prediction)
pub const NONE: u16 = 256;
const MINLEN: usize = 5;
const MAXVERIFY: usize = 400;

/// Features are packed one u16 per predictor: bucket << 9 | byte (byte 256 = none).
#[inline]
pub fn unpack(f: u16) -> (u16, u16) {
    (f & 0x1ff, f >> 9)
}

pub struct Predictors {
    tables: Vec<Vec<u32>>, // entry = chk16 << 16 | count8 << 8 | byte
    mask: usize,
    cur: [u32; N_CTX], // context hashes computed by predict(), reused by update()
    mt: Vec<u32>,      // hash of last MINLEN bytes -> index of the byte that followed
    ptr: usize,
    len: usize,
    wh: u32,  // hash of the current word prefix
    pwh: u32, // hash of the previous word
    line_start: usize,
    prev_start: usize,
}

#[inline]
fn mix(mut h: u32) -> u32 {
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

#[inline]
fn hash(bytes: &[u8], salt: u32) -> u32 {
    let mut h = 0x811c9dc5u32 ^ salt.wrapping_mul(0x9E37_79B1);
    for &b in bytes {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    mix(h)
}

#[inline]
fn is_word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c >= 128
}

fn len_bucket(l: usize) -> u16 {
    (match l {
        0 => 0,
        1..=16 => l,
        17..=24 => 17,
        25..=32 => 18,
        33..=48 => 19,
        49..=64 => 20,
        65..=128 => 21,
        129..=256 => 22,
        _ => 23,
    }) as u16
}

#[inline]
fn chk(h: u32) -> u32 {
    (h.wrapping_mul(0x9E37_79B1) >> 16) | 1 // never 0 so an empty slot is distinguishable
}

impl Predictors {
    /// Table sizes depend only on the data length, which the decoder knows.
    pub fn new(n: usize) -> Self {
        let bits = (usize::BITS - n.max(1).leading_zeros()).clamp(12, 22) as usize;
        Predictors {
            tables: (0..N_CTX).map(|_| vec![0u32; 1 << bits]).collect(),
            mask: (1 << bits) - 1,
            cur: [0; N_CTX],
            mt: vec![0u32; 1 << bits],
            ptr: 0,
            len: 0,
            wh: 0,
            pwh: 0,
            line_start: 0,
            prev_start: 0,
        }
    }

    /// out[0..NP] = packed predictions. `hist` = bytes seen so far.
    /// Must be called before every `update`.
    pub fn predict(&mut self, hist: &[u8], out: &mut [u16]) {
        let t = hist.len();
        let b = |i: usize| -> u8 { if t >= i { hist[t - i] } else { 0 } };
        for (m, &n) in ORDERS.iter().enumerate() {
            self.cur[m] = if t >= n { hash(&hist[t - n..], n as u32) } else { 0 };
        }
        self.cur[WORD] = mix(self.wh.wrapping_mul(31).wrapping_add(if self.wh == 0 { b(1) as u32 + 1 } else { 0 }) ^ 0x1000);
        self.cur[WORD2] = mix(self.wh.wrapping_mul(0x9E37_79B1) ^ self.pwh.wrapping_mul(0x85EB_CA6B) ^ 0x2000);
        self.cur[SPARSE] = mix(((b(2) as u32) << 8 | b(3) as u32) ^ 0x3000_0000);
        let col = t - self.line_start;
        let above = if self.prev_start + col < self.line_start { hist[self.prev_start + col] } else { 0 };
        self.cur[ABOVE] = mix(((above as u32) << 16 | (b(1) as u32) << 8 | (col == 0) as u32) ^ 0x4000_0000);

        for m in 0..N_CTX {
            let h = self.cur[m];
            let ent = self.tables[m][h as usize & self.mask];
            let (mut e, mut bk) = (NONE, 0u16);
            if h != 0 && ent != 0 && (ent >> 16) == chk(h) {
                e = (ent & 0xff) as u16;
                bk = ((ent >> 8) & 0xff).min(15) as u16;
            }
            out[m] = bk << 9 | e;
        }
        out[N_CTX] = if self.len > 0 { len_bucket(self.len) << 9 | hist[self.ptr] as u16 } else { NONE };
    }

    /// Call after appending the byte: `hist` now includes it.
    pub fn update(&mut self, hist: &[u8]) {
        let t = hist.len() - 1; // index of the new byte
        let c = hist[t];
        for m in 0..N_CTX {
            let h = self.cur[m];
            if h == 0 {
                continue;
            }
            let slot = &mut self.tables[m][h as usize & self.mask];
            let ck = chk(h);
            let ent = *slot;
            *slot = if ent != 0 && (ent >> 16) == ck && (ent & 0xff) as u8 == c {
                (ck << 16) | (((ent >> 8) & 0xff) + 1).min(255) << 8 | c as u32
            } else {
                (ck << 16) | (1 << 8) | c as u32
            };
        }
        // word / line state
        if is_word(c) {
            self.wh = mix(self.wh.wrapping_add(c as u32 + 1).wrapping_mul(0x0100_0193)) | 1;
        } else if self.wh != 0 {
            self.pwh = self.wh;
            self.wh = 0;
        }
        if c == b'\n' {
            self.prev_start = self.line_start;
            self.line_start = t + 1;
        }
        // match model
        if self.len > 0 && hist[self.ptr] == c {
            self.len += 1;
            self.ptr += 1;
        } else {
            self.len = 0;
        }
        if hist.len() >= MINLEN {
            let h = hash(&hist[hist.len() - MINLEN..], 99) as usize & self.mask;
            if self.len == 0 {
                let cand = self.mt[h] as usize; // index of the byte after the earlier occurrence
                if cand > 0 {
                    let mut l = 0;
                    while l < MAXVERIFY && l < cand && hist[cand - 1 - l] == hist[t - l] {
                        l += 1;
                    }
                    if l >= MINLEN {
                        self.len = l;
                        self.ptr = cand;
                    }
                }
            }
            self.mt[h] = hist.len() as u32;
        }
    }
}

/// Packed features (NP u16) for every position of `data`.
pub fn precompute(data: &[u8]) -> Vec<u16> {
    let mut p = Predictors::new(data.len());
    let mut out = vec![0u16; data.len() * NP];
    for t in 0..data.len() {
        p.predict(&data[..t], &mut out[t * NP..(t + 1) * NP]);
        p.update(&data[..t + 1]);
    }
    out
}

impl Snapshot for Predictors {
    fn save(&self, out: &mut Vec<u8>) {
        self.tables.save(out);
        self.mt.save(out);
        self.cur.iter().for_each(|v| v.save(out));
        for v in [self.ptr, self.len, self.line_start, self.prev_start] {
            v.save(out);
        }
        self.wh.save(out);
        self.pwh.save(out);
    }
    fn load(&mut self, r: &mut Reader) {
        self.tables.load(r);
        self.mt.load(r);
        self.cur.iter_mut().for_each(|v| v.load(r));
        for v in [&mut self.ptr, &mut self.len, &mut self.line_start, &mut self.prev_start] {
            v.load(r);
        }
        self.wh.load(r);
        self.pwh.load(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incremental_equals_precompute() {
        let data: Vec<u8> = b"the quick brown fox jumps over the lazy dog.\n  the quick brown fox again!\n".repeat(5);
        let all = precompute(&data);
        let mut p = Predictors::new(data.len());
        let mut f = vec![0u16; NP];
        let mut hist = Vec::new();
        for t in 0..data.len() {
            p.predict(&hist, &mut f);
            assert_eq!(&f[..], &all[t * NP..(t + 1) * NP]);
            hist.push(data[t]);
            p.update(&hist);
        }
        // on repeated text the match model and high orders must predict the next byte
        let last = &all[(data.len() - 1) * NP..];
        let (e, b) = unpack(last[N_CTX]);
        assert_eq!(e, data[data.len() - 1] as u16);
        assert!(b > 0);
        let (e, _) = unpack(last[N_ORD - 1]);
        assert_eq!(e, data[data.len() - 1] as u16);
    }
}
