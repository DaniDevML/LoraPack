//! 64-bit carry-propagating range coder (LZMA style) + a small adaptive model.

use crate::ckpt::{Reader, Snapshot};

pub struct Encoder {
    low: u128,
    range: u64,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl Encoder {
    pub fn new() -> Self {
        Encoder { low: 0, range: u64::MAX, cache: 0, cache_size: 1, out: Vec::new() }
    }

    fn shift_low(&mut self) {
        let low64 = self.low as u64;
        if low64 < 0xFF00_0000_0000_0000 || (self.low >> 64) != 0 {
            let carry = (self.low >> 64) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = (low64 >> 56) as u8;
        }
        self.cache_size += 1;
        self.low = ((low64 & 0x00FF_FFFF_FFFF_FFFF) as u128) << 8;
    }

    #[inline]
    pub fn encode(&mut self, cum: u32, freq: u32, total: u32) {
        let r = self.range / total as u64;
        self.low += (r * cum as u64) as u128;
        self.range = r * freq as u64;
        while self.range < (1 << 56) {
            self.range <<= 8;
            self.shift_low();
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        // pick the value in [low, low+range) with the most trailing zero bits
        let hi = self.low + self.range as u128;
        for k in (0..=64u32).rev() {
            let m = (1u128 << k) - 1;
            let v = (self.low + m) & !m;
            if v < hi {
                self.low = v;
                break;
            }
        }
        for _ in 0..9 {
            self.shift_low();
        }
        while self.out.last() == Some(&0) {
            self.out.pop();
        }
        // first byte is always the dummy cache byte
        if !self.out.is_empty() {
            self.out.remove(0);
        }
        self.out
    }
}

pub struct Decoder<'a> {
    code: u64,
    range: u64,
    data: &'a [u8],
    pos: usize,
    r: u64,
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut d = Decoder { code: 0, range: u64::MAX, data, pos: 0, r: 1 };
        for _ in 0..8 {
            d.code = (d.code << 8) | d.next() as u64;
        }
        d
    }
    #[inline]
    fn next(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }
    /// Returns a target in [0,total); follow with `consume`.
    #[inline]
    pub fn target(&mut self, total: u32) -> u32 {
        self.r = self.range / total as u64;
        ((self.code / self.r) as u32).min(total - 1)
    }
    #[inline]
    pub fn consume(&mut self, cum: u32, freq: u32) {
        self.code -= self.r * cum as u64;
        self.range = self.r * freq as u64;
        while self.range < (1 << 56) {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next() as u64;
        }
    }
}

/// Adaptive order-0 frequency model for small alphabets (used for LoRA weights).
pub struct Adaptive {
    f: Vec<u32>,
    total: u32,
}
impl Adaptive {
    pub fn new(n: usize) -> Self {
        Adaptive { f: vec![1; n], total: n as u32 }
    }
    fn bump(&mut self, s: usize) {
        self.f[s] += 24;
        self.total += 24;
        if self.total > 1 << 15 {
            self.total = 0;
            for v in self.f.iter_mut() {
                *v = (*v + 1) / 2;
                self.total += *v;
            }
        }
    }
    pub fn encode(&mut self, e: &mut Encoder, s: usize) {
        let cum: u32 = self.f[..s].iter().sum();
        e.encode(cum, self.f[s], self.total);
        self.bump(s);
    }
    pub fn decode(&mut self, d: &mut Decoder) -> usize {
        let t = d.target(self.total);
        let mut cum = 0;
        let mut s = 0;
        while cum + self.f[s] <= t {
            cum += self.f[s];
            s += 1;
        }
        d.consume(cum, self.f[s]);
        self.bump(s);
        s
    }
}

impl Snapshot for Encoder {
    fn save(&self, out: &mut Vec<u8>) {
        self.low.save(out);
        self.range.save(out);
        self.cache.save(out);
        self.cache_size.save(out);
        self.out.save(out);
    }
    fn load(&mut self, r: &mut Reader) {
        self.low.load(r);
        self.range.load(r);
        self.cache.load(r);
        self.cache_size.load(r);
        self.out.load(r);
    }
}

/// The position in the payload, not the payload itself.
impl Snapshot for Decoder<'_> {
    fn save(&self, out: &mut Vec<u8>) {
        self.code.save(out);
        self.range.save(out);
        self.pos.save(out);
        self.r.save(out);
    }
    fn load(&mut self, r: &mut Reader) {
        self.code.load(r);
        self.range.load(r);
        self.pos.load(r);
        self.r.load(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let mut rng = crate::math::Rng(12345);
        let syms: Vec<usize> = (0..20000)
            .map(|_| {
                let a = rng.below(7);
                if a < 5 { 0 } else { a }
            })
            .collect();
        let mut e = Encoder::new();
        let mut m = Adaptive::new(8);
        for &s in &syms {
            m.encode(&mut e, s);
        }
        let bytes = e.finish();
        let mut d = Decoder::new(&bytes);
        let mut m = Adaptive::new(8);
        for &s in &syms {
            assert_eq!(m.decode(&mut d), s);
        }
    }
}
