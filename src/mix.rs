//! Geometric mixing of byte distributions with weights learned while coding:
//!     p(s) proportional to exp(sum_i w_i ln p_i(s))
//! and w moved down the gradient of the code length, -ln p(byte). One weight vector per selector value.

use crate::ckpt::{Reader, Snapshot};
use crate::math::{ln_f, softmax};
use crate::model::cum_freqs;
use crate::ppm::Ppm;

/// Longest context and memory bound of the file model, part of the file format (the order is in the header).
pub const FILE_ORDER: u8 = 7;
const FILE_NODES: usize = 1 << 25; // 400 MB
const RATE: f32 = 0.002;

/// The second expert of the mixed mode: a context model of the file itself and the weights that combine it with the
/// network's distribution. One weight pair per length of the longest context seen before.
pub struct FileMix {
    ppm: Ppm,
    mixer: Mixer,
    own: [f32; 256],
}

impl FileMix {
    pub fn new(order: u8) -> FileMix {
        FileMix { ppm: Ppm::new(order as usize, FILE_NODES), mixer: Mixer::new(SETS, &[0.6, 0.6], RATE), own: [0.0; 256] }
    }

    /// Replaces the network's frequencies (`cum` of total `tot`) by the mixture's; returns their total.
    pub fn mix(&mut self, cum: &mut [u32; 257], tot: u32) -> u32 {
        let mut net = [0f32; 256];
        for s in 0..256 {
            net[s] = (cum[s + 1] - cum[s]) as f32 / tot as f32;
        }
        self.ppm.predict(&mut self.own);
        let p = self.mixer.mix(self.ppm.deepest.min(SETS - 1), &[&net, &self.own]);
        let mut logits = [0f32; 256];
        for s in 0..256 {
            logits[s] = ln_f(p[s].max(1e-30));
        }
        cum_freqs(&logits, cum)
    }

    pub fn update(&mut self, byte: u8) {
        self.mixer.update(byte as usize);
        self.ppm.update(byte);
    }
}

const SETS: usize = 13;

/// Nothing in the other modes.
impl Snapshot for Option<FileMix> {
    fn save(&self, out: &mut Vec<u8>) {
        if let Some(f) = self {
            f.ppm.save(out);
            f.mixer.weights.save(out);
        }
    }
    fn load(&mut self, r: &mut Reader) {
        if let Some(f) = self {
            f.ppm.load(r);
            f.mixer.weights.load(r);
        }
    }
}

pub struct Mixer {
    n: usize,
    rate: f32,
    weights: Vec<f32>,
    /// ln p_i(s) of the last `mix`, n x 256
    logs: Vec<f32>,
    p: [f32; 256],
    set: usize,
}

impl Mixer {
    /// `n` experts, `sets` weight vectors, all starting at `init`.
    pub fn new(sets: usize, init: &[f32], rate: f32) -> Mixer {
        let n = init.len();
        let weights = init.iter().copied().cycle().take(n * sets).collect();
        Mixer { n, rate, weights, logs: vec![0.0; n * 256], p: [0.0; 256], set: 0 }
    }

    pub fn mix(&mut self, set: usize, experts: &[&[f32; 256]]) -> &[f32; 256] {
        debug_assert_eq!(experts.len(), self.n);
        self.set = set;
        self.p = [0.0; 256];
        for (i, e) in experts.iter().enumerate() {
            let w = self.weights[set * self.n + i];
            for s in 0..256 {
                let l = ln_f(e[s].max(1e-30));
                self.logs[i * 256 + s] = l;
                self.p[s] += w * l;
            }
        }
        softmax(&mut self.p);
        &self.p
    }

    pub fn update(&mut self, byte: usize) {
        for i in 0..self.n {
            let logs = &self.logs[i * 256..(i + 1) * 256];
            let mean: f32 = logs.iter().zip(&self.p).map(|(&l, &p)| l * p).sum();
            let w = &mut self.weights[self.set * self.n + i];
            *w = (*w + self.rate * (logs[byte] - mean)).clamp(-4.0, 4.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_is_accurate() {
        for i in 1..20000 {
            let x = i as f32 * 0.000_13;
            assert!((ln_f(x) - x.ln()).abs() < 2e-6 * (1.0 + x.ln().abs()), "{x}: {} {}", ln_f(x), x.ln());
        }
    }

    #[test]
    fn follows_the_better_expert() {
        let mut good = [0.001f32 / 255.0; 256];
        good[7] = 0.999;
        let flat = [1.0f32 / 256.0; 256];
        let mut m = Mixer::new(1, &[0.3, 0.3], 0.02);
        for _ in 0..2000 {
            m.mix(0, &[&flat, &good]);
            m.update(7);
        }
        assert!(m.mix(0, &[&flat, &good])[7] > 0.99);
    }
}
