//! Byte-level MLP mixer with optional LoRA adapters, forward + manual backward.
//!
//! Input slots (each looks up a D-dim embedding; all concatenated):
//!   K  context slots   : the previous K bytes
//!   NP predictor slots : the byte proposed by each adaptive predictor (pred.rs)
//!   NP confidence slots: that predictor's confidence bucket
//!
//!   h1 = relu(W1' x  + b1)     W' = W + B(A x)    (H)
//!   h2 = relu(W2' h1 + b2)                        (H)
//!   lg = Wo' h2 + bo  (+ wb[m][bucket] on each predictor's proposed byte)
//!
//! LoRA is applied to W1, W2, Wo. With the base frozen, layer 1 is a sum of
//! table rows T[slot][token] = W1_slot * E[token], so a decoder step costs ~2 matvecs.

use crate::math::*;
use crate::pred::{unpack, NB, NONE, NP};

pub const VOCAB: usize = 257; // 256 bytes + start-of-file pad token
pub const PAD: u16 = 256;
pub const LORA_SCALE: f32 = 1.0;
pub const TOT: u32 = 1 << 22; // total of the coding frequencies

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub k: usize,
    pub d: usize,
    pub h: usize,
}

pub struct Layout {
    pub emb: usize,
    pub pemb: usize,
    pub bemb: usize,
    pub w1: usize,
    pub b1: usize,
    pub w2: usize,
    pub b2: usize,
    pub wo: usize,
    pub bo: usize,
    pub wb: usize,
    pub total: usize,
}

impl Config {
    pub fn slots(&self) -> usize {
        self.k + 2 * NP
    }
    pub fn in1(&self) -> usize {
        self.slots() * self.d
    }
    pub fn layout(&self) -> Layout {
        let (h, in1, d) = (self.h, self.in1(), self.d);
        let emb = 0;
        let pemb = emb + VOCAB * d;
        let bemb = pemb + NP * VOCAB * d;
        let w1 = bemb + NP * NB * d;
        let b1 = w1 + h * in1;
        let w2 = b1 + h;
        let b2 = w2 + h * h;
        let wo = b2 + h;
        let bo = wo + 256 * h;
        let wb = bo + 256;
        Layout { emb, pemb, bemb, w1, b1, w2, b2, wo, bo, wb, total: wb + NP * NB }
    }
    /// (in, out) of the three adapted layers
    pub fn dims(&self) -> [(usize, usize); 3] {
        [(self.in1(), self.h), (self.h, self.h), (self.h, 256)]
    }
    /// offset of the embedding row for (slot, token) in the flat params
    #[inline]
    pub fn emb_off(&self, lay: &Layout, s: usize, tok: usize) -> usize {
        if s < self.k {
            lay.emb + tok * self.d
        } else if s < self.k + NP {
            lay.pemb + ((s - self.k) * VOCAB + tok) * self.d
        } else {
            lay.bemb + ((s - self.k - NP) * NB + tok) * self.d
        }
    }
    /// row index of (slot, token) in the layer-1 table
    #[inline]
    pub fn table_row(&self, s: usize, tok: usize) -> usize {
        if s < self.k {
            s * VOCAB + tok
        } else if s < self.k + NP {
            s * VOCAB + tok
        } else {
            (self.k + NP) * VOCAB + (s - self.k - NP) * NB + tok
        }
    }
    pub fn table_rows(&self) -> usize {
        (self.k + NP) * VOCAB + NP * NB
    }
    fn slot_vocab(&self, s: usize) -> usize {
        if s < self.k + NP {
            VOCAB
        } else {
            NB
        }
    }
}

pub struct Base {
    pub cfg: Config,
    pub p: Vec<f32>,
    /// empty => dense layer-1 (used while training the base)
    pub table: Vec<f32>,
    /// transposed W2 and Wo for the sparse inference path (built with the table)
    pub w2t: Vec<f32>,
    pub wot: Vec<f32>,
}

impl Base {
    pub fn random(cfg: Config, seed: u64) -> Base {
        let lay = cfg.layout();
        let mut p = vec![0f32; lay.total];
        let mut rng = Rng(seed | 1);
        for v in &mut p[lay.emb..lay.w1] {
            *v = 0.5 * rng.uni();
        }
        let mut fill = |off: usize, n: usize, fan_in: usize, gain: f32| {
            let a = gain * (6.0 / fan_in as f32).sqrt();
            for v in &mut p[off..off + n] {
                *v = a * rng.uni();
            }
        };
        fill(lay.w1, cfg.h * cfg.in1(), cfg.in1(), 1.0);
        fill(lay.w2, cfg.h * cfg.h, cfg.h, 1.0);
        fill(lay.wo, 256 * cfg.h, cfg.h, 0.5);
        // wb starts at 0
        Base { cfg, p, table: Vec::new(), w2t: Vec::new(), wot: Vec::new() }
    }

    pub fn build_table(&mut self) {
        let c = self.cfg;
        let lay = c.layout();
        let (d, h, in1) = (c.d, c.h, c.in1());
        let mut t = vec![0f32; c.table_rows() * h];
        let w1 = &self.p[lay.w1..lay.w1 + h * in1];
        for s in 0..c.slots() {
            for tok in 0..c.slot_vocab(s) {
                let eo = c.emb_off(&lay, s, tok);
                let e = &self.p[eo..eo + d];
                let r = c.table_row(s, tok);
                let row = &mut t[r * h..(r + 1) * h];
                for o in 0..h {
                    let w = &w1[o * in1 + s * d..o * in1 + (s + 1) * d];
                    let mut a = 0f32;
                    for j in 0..d {
                        a += w[j] * e[j];
                    }
                    row[o] = a;
                }
            }
        }
        self.table = t;
        let transpose = |w: &[f32], rows: usize, cols: usize| {
            let mut o = vec![0f32; w.len()];
            for r in 0..rows {
                for c in 0..cols {
                    o[c * rows + r] = w[r * cols + c];
                }
            }
            o
        };
        self.w2t = transpose(&self.p[lay.w2..lay.w2 + h * h], h, h);
        self.wot = transpose(&self.p[lay.wo..lay.wo + 256 * h], 256, h);
    }

    pub fn fingerprint(&self) -> u32 {
        let mut hsh: u32 = 0x811c9dc5;
        for v in [self.cfg.k, self.cfg.d, self.cfg.h] {
            hsh = (hsh ^ v as u32).wrapping_mul(16777619);
        }
        for v in &self.p {
            hsh = (hsh ^ v.to_bits()).wrapping_mul(16777619);
        }
        hsh
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut b = b"NCB2".to_vec();
        for v in [self.cfg.k, self.cfg.d, self.cfg.h] {
            b.extend_from_slice(&(v as u32).to_le_bytes());
        }
        for v in &self.p {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, b)
    }

    pub fn load(path: &str) -> Result<Base, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if b.len() < 16 || &b[..4] != b"NCB2" {
            return Err("not a base model file".into());
        }
        let r = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let cfg = Config { k: r(0), d: r(1), h: r(2) };
        let n = cfg.layout().total;
        if b.len() != 16 + 4 * n {
            return Err("base model size mismatch".into());
        }
        let p = b[16..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut base = Base { cfg, p, table: Vec::new(), w2t: Vec::new(), wot: Vec::new() };
        base.build_table();
        Ok(base)
    }
}

#[derive(Clone)]
pub struct Lora {
    pub rank: usize,
    pub mask: u8,
    /// per-layer rank (0 = layer not adapted)
    pub r: [usize; 3],
    pub dims: [(usize, usize); 3],
    /// (offset of A [r][in], offset of B [out][r]) per layer
    pub offs: [(usize, usize); 3],
    pub p: Vec<f32>,
}

impl Lora {
    pub fn zeros(cfg: Config, rank: usize, mask: u8) -> Lora {
        Lora::zeros_dims(cfg.dims(), rank, mask)
    }
    /// An all-zero adapter for three layers of the given (inputs, outputs).
    pub fn zeros_dims(dims: [(usize, usize); 3], rank: usize, mask: u8) -> Lora {
        let mut offs = [(0, 0); 3];
        let mut r = [0usize; 3];
        let mut o = 0;
        for l in 0..3 {
            let (i, out) = dims[l];
            r[l] = if mask >> l & 1 == 1 { rank } else { 0 };
            offs[l] = (o, o + r[l] * i);
            o += r[l] * i + out * r[l];
        }
        Lora { rank, mask, r, dims, offs, p: vec![0.0; o] }
    }
    pub fn random(cfg: Config, rank: usize, mask: u8, seed: u64) -> Lora {
        Lora::random_dims(cfg.dims(), rank, mask, seed)
    }
    pub fn random_dims(dims: [(usize, usize); 3], rank: usize, mask: u8, seed: u64) -> Lora {
        let mut l = Lora::zeros_dims(dims, rank, mask);
        let mut rng = Rng(seed | 1);
        for li in 0..3 {
            let (i, _) = l.dims[li];
            let a = 1.0 / (i as f32).sqrt();
            let (ao, bo) = l.offs[li];
            for v in &mut l.p[ao..bo] {
                *v = a * rng.uni();
            }
        }
        l
    }
    pub fn a(&self, l: usize) -> &[f32] {
        let (i, _) = self.dims[l];
        &self.p[self.offs[l].0..self.offs[l].0 + self.r[l] * i]
    }
    pub fn b(&self, l: usize) -> &[f32] {
        let (_, o) = self.dims[l];
        &self.p[self.offs[l].1..self.offs[l].1 + o * self.r[l]]
    }
    /// 6 tensors in order A0,B0,A1,B1,A2,B2 as (offset, len)
    pub fn tensors(&self) -> [(usize, usize); 6] {
        let mut t = [(0, 0); 6];
        for l in 0..3 {
            let (i, o) = self.dims[l];
            t[2 * l] = (self.offs[l].0, self.r[l] * i);
            t[2 * l + 1] = (self.offs[l].1, o * self.r[l]);
        }
        t
    }
}

pub struct Scratch {
    pub x: Vec<f32>,
    pub z1: Vec<f32>,
    pub h1: Vec<f32>,
    pub z2: Vec<f32>,
    pub h2: Vec<f32>,
    pub lg: Vec<f32>,
    u: [Vec<f32>; 3],
    du: Vec<f32>,
    d1: Vec<f32>,
    d2: Vec<f32>,
    dx: Vec<f32>,
}

impl Scratch {
    pub fn new(cfg: Config, rank: usize) -> Scratch {
        let r = rank.max(1);
        Scratch {
            x: vec![0.0; cfg.in1()],
            z1: vec![0.0; cfg.h],
            h1: vec![0.0; cfg.h],
            z2: vec![0.0; cfg.h],
            h2: vec![0.0; cfg.h],
            lg: vec![0.0; 256],
            u: [vec![0.0; r], vec![0.0; r], vec![0.0; r]],
            du: vec![0.0; r],
            d1: vec![0.0; cfg.h],
            d2: vec![0.0; cfg.h],
            dx: vec![0.0; cfg.in1()],
        }
    }
}

pub fn lora_fwd(l: &Lora, li: usize, x: &[f32], u: &mut [f32], y: &mut [f32]) {
    let r = l.r[li];
    if r == 0 {
        return;
    }
    let u = &mut u[..r];
    u.fill(0.0);
    matvec_acc(l.a(li), l.dims[li].0, x, u);
    for v in u.iter_mut() {
        *v *= LORA_SCALE;
    }
    matvec_acc(l.b(li), r, u, y);
}

#[allow(clippy::too_many_arguments)]
pub fn lora_bwd(l: &Lora, li: usize, x: &[f32], u: &[f32], dy: &[f32], g: &mut [f32], dx: Option<&mut [f32]>, du: &mut [f32]) {
    let r = l.r[li];
    if r == 0 {
        return;
    }
    let (inp, out) = l.dims[li];
    let (ao, bo) = l.offs[li];
    let u = &u[..r];
    let du = &mut du[..r];
    outer_acc(&mut g[bo..bo + out * r], r, dy, u);
    du.fill(0.0);
    matvec_t_acc(l.b(li), r, dy, du);
    for v in du.iter_mut() {
        *v *= LORA_SCALE;
    }
    outer_acc(&mut g[ao..ao + r * inp], inp, du, x);
    if let Some(dx) = dx {
        matvec_t_acc(l.a(li), inp, du, dx);
    }
}

/// Logits for the next byte. `tok` has `cfg.slots()` tokens: K previous bytes
/// (most recent first), then NP predicted bytes, then NP confidence buckets.
pub fn forward(base: &Base, lora: Option<&Lora>, tok: &[u16], s: &mut Scratch) {
    let c = base.cfg;
    let lay = c.layout();
    let (d, h, in1) = (c.d, c.h, c.in1());
    let p = &base.p;
    let table_mode = !base.table.is_empty();
    if !table_mode || lora.is_some() {
        for si in 0..c.slots() {
            let o = c.emb_off(&lay, si, tok[si] as usize);
            s.x[si * d..(si + 1) * d].copy_from_slice(&p[o..o + d]);
        }
    }
    s.z1.copy_from_slice(&p[lay.b1..lay.b1 + h]);
    if table_mode {
        for si in 0..c.slots() {
            let o = c.table_row(si, tok[si] as usize) * h;
            for (a, b) in s.z1.iter_mut().zip(&base.table[o..o + h]) {
                *a += *b;
            }
        }
    } else {
        matvec_acc(&p[lay.w1..lay.w1 + h * in1], in1, &s.x, &mut s.z1);
    }
    if let Some(l) = lora {
        lora_fwd(l, 0, &s.x, &mut s.u[0], &mut s.z1);
    }
    for j in 0..h {
        s.h1[j] = s.z1[j].max(0.0);
    }

    s.z2.copy_from_slice(&p[lay.b2..lay.b2 + h]);
    if table_mode {
        sparse_acc(&base.w2t, h, &s.h1, &mut s.z2);
    } else {
        matvec_acc(&p[lay.w2..lay.w2 + h * h], h, &s.h1, &mut s.z2);
    }
    if let Some(l) = lora {
        lora_fwd(l, 1, &s.h1, &mut s.u[1], &mut s.z2);
    }
    for j in 0..h {
        s.h2[j] = s.z2[j].max(0.0);
    }

    s.lg.copy_from_slice(&p[lay.bo..lay.bo + 256]);
    if table_mode {
        sparse_acc(&base.wot, 256, &s.h2, &mut s.lg);
    } else {
        matvec_acc(&p[lay.wo..lay.wo + 256 * h], h, &s.h2, &mut s.lg);
    }
    if let Some(l) = lora {
        lora_fwd(l, 2, &s.h2, &mut s.u[2], &mut s.lg);
    }
    for m in 0..NP {
        let (e, b) = (tok[c.k + m], tok[c.k + NP + m] as usize);
        if e != NONE {
            s.lg[e as usize] += p[lay.wb + m * NB + b];
        }
    }
}

/// Turn logits into cumulative integer frequencies (every symbol >= 1). Returns total.
pub fn cum_freqs(logits: &[f32], cum: &mut [u32; 257]) -> u32 {
    let mut m = f32::NEG_INFINITY;
    for &v in logits {
        m = m.max(v);
    }
    let mut e = [0f32; 256];
    let mut sum = 0f32;
    for i in 0..256 {
        e[i] = exp_f(logits[i] - m);
        sum += e[i];
    }
    let scale = (TOT - 256) as f32 / sum;
    cum[0] = 0;
    for i in 0..256 {
        cum[i + 1] = cum[i] + 1 + (e[i] * scale) as u32;
    }
    cum[256]
}

/// Forward + backward for one sample. Accumulates into `gb` (base, same layout as
/// base.p, requires dense layer-1) and/or `gl` (LoRA). Returns loss in nats.
#[allow(clippy::too_many_arguments)]
pub fn backward(
    base: &Base,
    lora: Option<&Lora>,
    tok: &[u16],
    target: usize,
    s: &mut Scratch,
    mut gb: Option<&mut [f32]>,
    mut gl: Option<&mut [f32]>,
) -> f32 {
    forward(base, lora, tok, s);
    backward_from_forward(base, lora, tok, target, s, gb.as_deref_mut(), gl.as_deref_mut())
}

/// Backward pass for a sample whose forward pass has just been run into `s` (same `base`, `lora`, `tok`).
/// With only adapters being trained, layers below the lowest adapted one are not back-propagated through.
#[allow(clippy::too_many_arguments)]
pub fn backward_from_forward(
    base: &Base,
    lora: Option<&Lora>,
    tok: &[u16],
    target: usize,
    s: &mut Scratch,
    mut gb: Option<&mut [f32]>,
    mut gl: Option<&mut [f32]>,
) -> f32 {
    let lora_only = gb.is_none() && lora.is_some();
    let lmask = lora.map_or(0, |l| l.mask);
    let need_d2 = !lora_only || lmask & 3 != 0; // gradient w.r.t. the second layer's output
    let need_d1 = !lora_only || lmask & 1 != 0; // ... and the first layer's
    let c = base.cfg;
    let lay = c.layout();
    let (d, h, in1) = (c.d, c.h, c.in1());
    let p = &base.p;
    if gb.is_some() {
        assert!(base.table.is_empty());
    }

    let mut pr = [0f32; 256];
    pr.copy_from_slice(&s.lg);
    softmax(&mut pr);
    let loss = -pr[target].max(1e-30).ln();
    pr[target] -= 1.0;
    let dlg = pr;

    if let Some(g) = gb.as_deref_mut() {
        for m in 0..NP {
            let (e, b) = (tok[c.k + m], tok[c.k + NP + m] as usize);
            if e != NONE {
                g[lay.wb + m * NB + b] += dlg[e as usize];
            }
        }
        for (a, b) in g[lay.bo..lay.bo + 256].iter_mut().zip(&dlg) {
            *a += *b;
        }
        outer_acc(&mut g[lay.wo..lay.wo + 256 * h], h, &dlg, &s.h2);
    }
    if need_d2 {
        s.d2.fill(0.0);
        matvec_t_acc(&p[lay.wo..lay.wo + 256 * h], h, &dlg, &mut s.d2);
    }
    if let (Some(l), Some(g)) = (lora, gl.as_deref_mut()) {
        lora_bwd(l, 2, &s.h2, &s.u[2], &dlg, g, if need_d2 { Some(&mut s.d2) } else { None }, &mut s.du);
    }
    if need_d2 {
        for j in 0..h {
            if s.z2[j] <= 0.0 {
                s.d2[j] = 0.0;
            }
        }
    }

    if let Some(g) = gb.as_deref_mut() {
        for (a, b) in g[lay.b2..lay.b2 + h].iter_mut().zip(&s.d2) {
            *a += *b;
        }
        outer_acc(&mut g[lay.w2..lay.w2 + h * h], h, &s.d2, &s.h1);
    }
    if need_d1 {
        s.d1.fill(0.0);
        matvec_t_acc(&p[lay.w2..lay.w2 + h * h], h, &s.d2, &mut s.d1);
    }
    if let (Some(l), Some(g)) = (lora, gl.as_deref_mut()) {
        if need_d2 {
            lora_bwd(l, 1, &s.h1, &s.u[1], &s.d2, g, if need_d1 { Some(&mut s.d1) } else { None }, &mut s.du);
        }
    }
    if need_d1 {
        for j in 0..h {
            if s.z1[j] <= 0.0 {
                s.d1[j] = 0.0;
            }
        }
    }

    if let (Some(l), Some(g)) = (lora, gl.as_deref_mut()) {
        // embeddings are frozen whenever LoRA is trained, so no dx is needed here
        if need_d1 {
            lora_bwd(l, 0, &s.x, &s.u[0], &s.d1, g, None, &mut s.du);
        }
    }
    if let Some(g) = gb.as_deref_mut() {
        for (a, b) in g[lay.b1..lay.b1 + h].iter_mut().zip(&s.d1) {
            *a += *b;
        }
        outer_acc(&mut g[lay.w1..lay.w1 + h * in1], in1, &s.d1, &s.x);
        s.dx.fill(0.0);
        matvec_t_acc(&p[lay.w1..lay.w1 + h * in1], in1, &s.d1, &mut s.dx);
        for si in 0..c.slots() {
            let o = c.emb_off(&lay, si, tok[si] as usize);
            for (a, b) in g[o..o + d].iter_mut().zip(&s.dx[si * d..(si + 1) * d]) {
                *a += *b;
            }
        }
    }
    loss
}

/// Fill `out` (cfg.slots() tokens) for position t of `data`; `feats` = the NP packed
/// predictor outputs for this position.
#[inline]
pub fn make_tokens(data: &[u8], t: usize, k: usize, feats: &[u16], out: &mut [u16]) {
    for i in 0..k {
        out[i] = if t > i { data[t - 1 - i] as u16 } else { PAD };
    }
    for m in 0..NP {
        let (e, b) = unpack(feats[m]);
        out[k + m] = e;
        out[k + NP + m] = b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(cfg: Config) -> Vec<u16> {
        // context bytes, predicted bytes (one NONE), buckets
        let mut t = vec![5u16, 256, 17][..cfg.k].to_vec();
        for m in 0..NP {
            t.push(if m == 2 { NONE } else { (m * 19 + 3) as u16 });
        }
        for m in 0..NP {
            t.push(if m == 2 { 0 } else { (m % 20 + 2) as u16 });
        }
        t
    }

    fn loss(base: &Base, lora: Option<&Lora>, tok: &[u16], tgt: usize) -> f32 {
        let mut s = Scratch::new(base.cfg, lora.map_or(1, |l| l.rank));
        forward(base, lora, tok, &mut s);
        let mut p = s.lg.clone();
        softmax(&mut p);
        -p[tgt].ln()
    }

    fn check(analytic: &[f32], params: &mut [f32], f: &mut dyn FnMut(&[f32]) -> f32, n: usize) {
        let mut rng = Rng(99);
        let mut bad = 0;
        let mut tested = 0;
        for _ in 0..n {
            let i = rng.below(params.len());
            let eps = 1e-2;
            let o = params[i];
            params[i] = o + eps;
            let lp = f(params);
            params[i] = o - eps;
            let lm = f(params);
            params[i] = o;
            let num = (lp - lm) / (2.0 * eps);
            if num.abs() < 1e-4 && analytic[i].abs() < 1e-4 {
                continue;
            }
            tested += 1;
            if (num - analytic[i]).abs() > 0.05 * num.abs().max(analytic[i].abs()) + 2e-3 {
                bad += 1;
            }
        }
        assert!(tested > 5, "too few informative params");
        assert!(bad * 10 <= tested, "gradient mismatch: {bad}/{tested}");
    }

    #[test]
    fn grad_check_base() {
        let cfg = Config { k: 3, d: 4, h: 16 };
        let mut base = Base::random(cfg, 7);
        let mut rng = Rng(5);
        let lay = cfg.layout();
        for v in &mut base.p[lay.wb..] {
            *v = 0.3 * rng.uni();
        }
        let tok = tokens(cfg);
        let mut s = Scratch::new(cfg, 1);
        let mut g = vec![0f32; base.p.len()];
        backward(&base, None, &tok, 42, &mut s, Some(&mut g), None);
        let mut b2 = Base { cfg, p: base.p.clone(), table: vec![], w2t: vec![], wot: vec![] };
        let mut p = base.p.clone();
        check(&g, &mut p, &mut |q| { b2.p.copy_from_slice(q); loss(&b2, None, &tok, 42) }, 1500);
    }

    #[test]
    fn grad_check_lora() {
        let cfg = Config { k: 3, d: 4, h: 16 };
        let mut base = Base::random(cfg, 7);
        base.build_table();
        let mut lora = Lora::random(cfg, 2, 7, 5);
        let mut rng = Rng(3);
        for v in lora.p.iter_mut() {
            *v += 0.3 * rng.uni(); // make B nonzero
        }
        let tok = tokens(cfg);
        let mut s = Scratch::new(cfg, 2);
        let mut g = vec![0f32; lora.p.len()];
        backward(&base, Some(&lora), &tok, 42, &mut s, None, Some(&mut g));
        let mut l2 = lora.clone();
        let mut p = lora.p.clone();
        check(&g, &mut p, &mut |q| { l2.p.copy_from_slice(q); loss(&base, Some(&l2), &tok, 42) }, 400);
    }

    #[test]
    fn table_matches_dense() {
        let cfg = Config { k: 3, d: 4, h: 16 };
        let dense = Base::random(cfg, 11);
        let mut tab = Base { cfg, p: dense.p.clone(), table: vec![], w2t: vec![], wot: vec![] };
        tab.build_table();
        let tok = tokens(cfg);
        let (mut a, mut b) = (Scratch::new(cfg, 1), Scratch::new(cfg, 1));
        forward(&dense, None, &tok, &mut a);
        forward(&tab, None, &tok, &mut b);
        for i in 0..256 {
            assert!((a.lg[i] - b.lg[i]).abs() < 1e-4);
        }
    }
}
