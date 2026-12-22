//! GRU base model (experiment branch `exp/recurrent-base`): the recurrent counterpart of the MLP base in model.rs.
//!
//! Same inputs as the MLP's predictor slots (the 13 adaptive history predictors of pred.rs: the byte each proposes and its
//! confidence bucket), but instead of the previous 12 bytes the model keeps a hidden state:
//!   h_t = GRU(h_{t-1}, [E_prev[x_{t-1}], E_p[m][pred_m], E_b[m][bucket_m] for m in 0..13])
//!   logits_t = Wo h_t + bo (+ wb[m][bucket_m] on each predictor's proposed byte), optionally + B(A h_t) (LoRA on Wo)
//! Coding is exactly as deterministic as the MLP's: the same fixed-order dot kernels, a table of precomputed input
//! projections, `exp` from math.rs, f32 + - * / only. The hidden state evolves identically in the encoder and the decoder.
//!
//! Adapters: only the output layer can be adapted (rank r on Wo). That needs no back-propagation through time: the hidden states
//! of the file are computed once with the frozen recurrence, and A, B are trained on (h_t, x_t) pairs. Adapting the recurrent
//! weights would need BPTT in the encoder and is not implemented.

use crate::codec::*;
use crate::math::*;
use crate::model::{cum_freqs, lora_bwd, lora_fwd, Config, Lora};
use crate::pred::{precompute, unpack, Predictors, NB, NONE, NP};
use crate::rc::{Decoder, Encoder};
use crate::train::{cosine, num_threads, Adam};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

pub const DE: usize = 32; // embedding of the previous byte
pub const DP: usize = 16; // embeddings of predicted bytes and confidence buckets
const VOCAB: usize = 257;
const PAD: u16 = 256;
pub const MAGIC: &[u8; 4] = b"NCG1";

pub struct Lay {
    pub emb: usize,
    pub pemb: usize,
    pub bemb: usize,
    pub wx: usize,
    pub bx: usize,
    pub wh: usize,
    pub bhn: usize,
    pub wo: usize,
    pub bo: usize,
    pub wb: usize,
    pub total: usize,
    pub inn: usize,
}

pub fn lay(h: usize) -> Lay {
    let inn = DE + 2 * NP * DP;
    let emb = 0;
    let pemb = emb + VOCAB * DE;
    let bemb = pemb + NP * VOCAB * DP;
    let wx = bemb + NP * NB * DP;
    let bx = wx + 3 * h * inn;
    let wh = bx + 3 * h;
    let bhn = wh + 3 * h * h;
    let wo = bhn + h;
    let bo = wo + 256 * h;
    let wb = bo + 256;
    Lay { emb, pemb, bemb, wx, bx, wh, bhn, wo, bo, wb, total: wb + NP * NB, inn }
}

pub struct GruBase {
    pub h: usize,
    pub p: Vec<f32>,
    /// rows of input projections: [prev byte (257)] [predictor m, byte e: 13*257] [predictor m, bucket b: 13*24], each 3H wide
    tbl: Vec<f32>,
    l: Lay,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp_f(-x))
}

fn tanh_f(x: f32) -> f32 {
    2.0 * sigmoid(2.0 * x) - 1.0
}

impl GruBase {
    pub fn from_params(h: usize, p: Vec<f32>) -> GruBase {
        let l = lay(h);
        assert_eq!(p.len(), l.total);
        let mut g = GruBase { h, p, tbl: Vec::new(), l };
        g.build_table();
        g
    }

    /// Small random model for tests.
    pub fn random(h: usize, seed: u64) -> GruBase {
        let l = lay(h);
        let mut rng = Rng(seed | 1);
        let mut p = vec![0f32; l.total];
        for v in &mut p[l.emb..l.wx] {
            *v = 0.5 * rng.uni();
        }
        let k = 1.0 / (h as f32).sqrt();
        for v in &mut p[l.wx..l.bx] {
            *v = k * rng.uni();
        }
        for v in &mut p[l.wh..l.bhn] {
            *v = k * rng.uni();
        }
        for v in &mut p[l.wo..l.bo] {
            *v = 0.5 * k * rng.uni();
        }
        GruBase::from_params(h, p)
    }

    fn build_table(&mut self) {
        let (h, l) = (self.h, &self.l);
        let g3 = 3 * h;
        let rows = VOCAB + NP * VOCAB + NP * NB;
        let mut t = vec![0f32; rows * g3];
        let mut fill = |row: usize, emb_off: usize, d: usize, col0: usize| {
            let e = &self.p[emb_off..emb_off + d];
            for o in 0..g3 {
                let w = &self.p[l.wx + o * l.inn + col0..l.wx + o * l.inn + col0 + d];
                let mut a = 0f32;
                for j in 0..d {
                    a += w[j] * e[j];
                }
                t[row * g3 + o] = a;
            }
        };
        for tok in 0..VOCAB {
            fill(tok, l.emb + tok * DE, DE, 0);
        }
        for m in 0..NP {
            for tok in 0..VOCAB {
                fill(VOCAB + m * VOCAB + tok, l.pemb + (m * VOCAB + tok) * DP, DP, DE + m * DP);
            }
            for b in 0..NB {
                fill(VOCAB + NP * VOCAB + m * NB + b, l.bemb + (m * NB + b) * DP, DP, DE + NP * DP + m * DP);
            }
        }
        self.tbl = t;
    }

    pub fn fingerprint(&self) -> u32 {
        let mut hsh: u32 = 0x811c9dc5;
        for v in [self.h, DE, DP] {
            hsh = (hsh ^ v as u32).wrapping_mul(16777619);
        }
        for v in &self.p {
            hsh = (hsh ^ v.to_bits()).wrapping_mul(16777619);
        }
        hsh
    }

    pub fn load(path: &str) -> Result<GruBase, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if b.len() < 16 || &b[..4] != MAGIC {
            return Err("not a GRU base model file".into());
        }
        let r = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (h, de, dp) = (r(0), r(1), r(2));
        if de != DE || dp != DP {
            return Err("unsupported embedding sizes".into());
        }
        let l = lay(h);
        if b.len() != 16 + 4 * l.total {
            return Err("GRU model size mismatch".into());
        }
        let p = b[16..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(GruBase::from_params(h, p))
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut b = MAGIC.to_vec();
        for v in [self.h, DE, DP] {
            b.extend_from_slice(&(v as u32).to_le_bytes());
        }
        for v in &self.p {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, b)
    }

    /// Config only used to size the output-layer LoRA (mask 4 uses dims (h, 256)).
    pub fn lora_cfg(&self) -> Config {
        Config { k: 0, d: DP, h: self.h }
    }

    /// Advance the hidden state by one byte: `prev` is the previous byte (PAD at the start), `feats` the 13 predictor outputs.
    pub fn advance(&self, s: &mut GruScratch, prev: u16, feats: &[u16]) {
        let (h, l) = (self.h, &self.l);
        let g3 = 3 * h;
        s.gi.copy_from_slice(&self.p[l.bx..l.bx + g3]);
        let mut add = |row: usize| {
            for (a, b) in s.gi.iter_mut().zip(&self.tbl[row * g3..(row + 1) * g3]) {
                *a += *b;
            }
        };
        add(prev as usize);
        for m in 0..NP {
            let (e, _) = unpack(feats[m]);
            add(VOCAB + m * VOCAB + e as usize);
        }
        for m in 0..NP {
            let (_, b) = unpack(feats[m]);
            add(VOCAB + NP * VOCAB + m * NB + b as usize);
        }
        s.gh.fill(0.0);
        matvec_acc(&self.p[l.wh..l.wh + g3 * h], h, &s.h, &mut s.gh);
        for j in 0..h {
            let r = sigmoid(s.gi[j] + s.gh[j]);
            let z = sigmoid(s.gi[h + j] + s.gh[h + j]);
            let ghn = s.gh[2 * h + j] + self.p[l.bhn + j];
            let n = tanh_f(s.gi[2 * h + j] + r * ghn);
            s.h[j] = (1.0 - z) * n + z * s.h[j];
        }
    }

    /// Logits for the next byte from a hidden state (without the adapter's contribution if `lora` is None).
    pub fn logits(&self, hid: &[f32], feats: &[u16], lora: Option<&Lora>, u: &mut [f32], lg: &mut [f32]) {
        let (h, l) = (self.h, &self.l);
        lg.copy_from_slice(&self.p[l.bo..l.bo + 256]);
        matvec_acc(&self.p[l.wo..l.wo + 256 * h], h, hid, lg);
        self.tail(hid, feats, lora, u, lg);
    }

    /// Same logits from the stored `bo + Wo h` of a file: used by the encoder to try many adapters without re-running the
    /// recurrence. It applies the adapter and the predictor biases in exactly the order of `logits`, so the result is bit-identical.
    pub fn logits_from_pre(&self, pre: &[f32], hid: &[f32], feats: &[u16], lora: Option<&Lora>, u: &mut [f32], lg: &mut [f32]) {
        lg.copy_from_slice(pre);
        self.tail(hid, feats, lora, u, lg);
    }

    fn tail(&self, hid: &[f32], feats: &[u16], lora: Option<&Lora>, u: &mut [f32], lg: &mut [f32]) {
        if let Some(lo) = lora {
            lora_fwd(lo, 2, hid, u, lg);
        }
        for m in 0..NP {
            let (e, b) = unpack(feats[m]);
            if e != NONE {
                lg[e as usize] += self.p[self.l.wb + m * NB + b as usize];
            }
        }
    }
}

/// Everything about a file that does not depend on the adapter: hidden states, `bo + Wo h` per byte, predictor features.
pub struct States {
    n: usize,
    hs: Vec<f32>,
    pre: Vec<f32>,
    feats: Vec<u16>,
}

pub fn run_states(base: &GruBase, data: &[u8]) -> States {
    let (n, h, l) = (data.len(), base.h, &base.l);
    let feats = precompute(data);
    let mut hs = vec![0f32; n * h];
    let mut pre = vec![0f32; n * 256];
    let mut s = GruScratch::new(h, 1);
    for t in 0..n {
        base.advance(&mut s, if t > 0 { data[t - 1] as u16 } else { PAD }, &feats[t * NP..(t + 1) * NP]);
        hs[t * h..(t + 1) * h].copy_from_slice(&s.h);
        let lg = &mut pre[t * 256..(t + 1) * 256];
        lg.copy_from_slice(&base.p[l.bo..l.bo + 256]);
        matvec_acc(&base.p[l.wo..l.wo + 256 * h], h, &s.h, lg);
    }
    States { n, hs, pre, feats }
}

/// Encode with the stored states (the recurrence is not re-run).
pub fn encode_from_states(base: &GruBase, st: &States, lora: Option<&Lora>, data: &[u8]) -> Vec<u8> {
    let h = base.h;
    let (mut cum, mut mixed) = ([0u32; 257], [0u32; 257]);
    let mut esc = Escape::new();
    let mut e = Encoder::new();
    let mut u = vec![0f32; lora.map_or(1, |l| l.rank).max(1)];
    let mut lg = vec![0f32; 256];
    for t in 0..st.n {
        base.logits_from_pre(&st.pre[t * 256..(t + 1) * 256], &st.hs[t * h..(t + 1) * h], &st.feats[t * NP..(t + 1) * NP], lora, &mut u, &mut lg);
        let tin = cum_freqs(&lg, &mut cum);
        let total = esc.mix(&cum, tin, &mut mixed);
        let b = data[t] as usize;
        e.encode(mixed[b], mixed[b + 1] - mixed[b], total);
        esc.update(b, &cum, tin);
    }
    e.finish()
}

pub struct GruScratch {
    gi: Vec<f32>,
    gh: Vec<f32>,
    pub h: Vec<f32>,
    pub lg: Vec<f32>,
    u: Vec<f32>,
}

impl GruScratch {
    pub fn new(h: usize, rank: usize) -> GruScratch {
        GruScratch { gi: vec![0.0; 3 * h], gh: vec![0.0; 3 * h], h: vec![0.0; h], lg: vec![0.0; 256], u: vec![0.0; rank.max(1)] }
    }
}

pub fn is_gru_file(path: &str) -> bool {
    std::fs::File::open(path).ok().and_then(|mut f| {
        use std::io::Read;
        let mut m = [0u8; 4];
        f.read_exact(&mut m).ok().map(|_| &m == MAGIC)
    }) == Some(true)
}

// ------------------------------------------------------------------------------------------------ coding

pub fn encode_stream_gru(base: &GruBase, lora: Option<&Lora>, data: &[u8]) -> Vec<u8> {
    let mut s = GruScratch::new(base.h, lora.map_or(1, |l| l.rank));
    let mut pr = Predictors::new(data.len());
    let mut feats = [0u16; NP];
    let (mut cum, mut mixed) = ([0u32; 257], [0u32; 257]);
    let mut esc = Escape::new();
    let mut e = Encoder::new();
    for t in 0..data.len() {
        pr.predict(&data[..t], &mut feats);
        base.advance(&mut s, if t > 0 { data[t - 1] as u16 } else { PAD }, &feats);
        let hid = s.h.clone();
        base.logits(&hid, &feats, lora, &mut s.u, &mut s.lg);
        let tin = cum_freqs(&s.lg, &mut cum);
        let total = esc.mix(&cum, tin, &mut mixed);
        let b = data[t] as usize;
        e.encode(mixed[b], mixed[b + 1] - mixed[b], total);
        esc.update(b, &cum, tin);
        pr.update(&data[..t + 1]);
    }
    e.finish()
}

pub fn decode_stream_gru(base: &GruBase, lora: Option<&Lora>, payload: &[u8], n: usize) -> Vec<u8> {
    let mut s = GruScratch::new(base.h, lora.map_or(1, |l| l.rank));
    let mut pr = Predictors::new(n);
    let mut feats = [0u16; NP];
    let (mut cum, mut mixed) = ([0u32; 257], [0u32; 257]);
    let mut esc = Escape::new();
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut d = Decoder::new(payload);
    for t in 0..n {
        pr.predict(&out, &mut feats);
        base.advance(&mut s, if t > 0 { out[t - 1] as u16 } else { PAD }, &feats);
        let hid = s.h.clone();
        base.logits(&hid, &feats, lora, &mut s.u, &mut s.lg);
        let tin = cum_freqs(&s.lg, &mut cum);
        let total = esc.mix(&cum, tin, &mut mixed);
        let target = d.target(total);
        let sym = mixed.partition_point(|&c| c <= target) - 1;
        d.consume(mixed[sym], mixed[sym + 1] - mixed[sym]);
        esc.update(sym, &cum, tin);
        out.push(sym as u8);
        pr.update(&out);
    }
    out
}

/// Ideal code length in bits of each file under the base model alone (no escape, no adapters); parallel over files.
pub fn evaluate_gru(base: &GruBase, files: &[&[u8]]) -> Vec<f64> {
    let next = AtomicUsize::new(0);
    let mut out = vec![0f64; files.len()];
    thread::scope(|sc| {
        let hs: Vec<_> = (0..num_threads())
            .map(|_| {
                sc.spawn(|| {
                    let mut res = Vec::new();
                    let mut cum = [0u32; 257];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= files.len() {
                            break;
                        }
                        let data = files[i];
                        let mut s = GruScratch::new(base.h, 1);
                        let mut pr = Predictors::new(data.len());
                        let mut feats = [0u16; NP];
                        let mut bits = 0f64;
                        for t in 0..data.len() {
                            pr.predict(&data[..t], &mut feats);
                            base.advance(&mut s, if t > 0 { data[t - 1] as u16 } else { PAD }, &feats);
                            let hid = s.h.clone();
                            base.logits(&hid, &feats, None, &mut s.u, &mut s.lg);
                            let total = cum_freqs(&s.lg, &mut cum);
                            let b = data[t] as usize;
                            bits += (total as f64 / (cum[b + 1] - cum[b]) as f64).log2();
                            pr.update(&data[..t + 1]);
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

// ------------------------------------------------------------------------------------------------ adapters (output layer)

pub struct GruTune {
    pub rank: usize,
    pub epochs: usize,
    pub batch: usize,
    pub lr: f32,
    pub seed: u64,
}

/// Overfit an output-layer LoRA (A: r x H, B: 256 x r) to `data` with the recurrence frozen. The hidden states and the
/// adapter-free logits of the whole file are computed once; training then only touches A and B.
pub fn finetune_gru(base: &GruBase, st: &States, data: &[u8], o: &GruTune) -> Lora {
    let (n, h) = (st.n, base.h);
    let (hs, pre, feats) = (&st.hs, &st.pre, &st.feats);
    let mut lora = Lora::random(base.lora_cfg(), o.rank, 4, o.seed);
    let mut idx: Vec<u32> = (0..n as u32).collect();
    let batch = o.batch.min(n).max(1);
    let total = n.div_ceil(batch) * o.epochs;
    let mut rng = Rng(o.seed ^ 0xdeadbeefcafe);
    let mut adam = Adam::new(lora.p.len());
    let nt = num_threads().min(batch.div_ceil(16)).max(1);
    let mut step = 0;
    for _ in 0..o.epochs {
        for i in (1..idx.len()).rev() {
            idx.swap(i, rng.below(i + 1));
        }
        for b in idx.chunks(batch) {
            let glen = lora.p.len();
            let chunk = b.len().div_ceil(nt).max(1);
            let mut g = vec![0f32; glen];
            let lr_ref = &lora;
            thread::scope(|sc| {
                let hsd: Vec<_> = b
                    .chunks(chunk)
                    .map(|part| {
                        let (hs, pre, feats) = (hs, pre, feats);
                        sc.spawn(move || {
                            let mut gl = vec![0f32; glen];
                            let (mut u, mut du) = (vec![0f32; lr_ref.rank], vec![0f32; lr_ref.rank]);
                            let mut lg = [0f32; 256];
                            for &t in part {
                                let t = t as usize;
                                let hid = &hs[t * h..(t + 1) * h];
                                base.logits_from_pre(&pre[t * 256..(t + 1) * 256], hid, &feats[t * NP..(t + 1) * NP], Some(lr_ref), &mut u, &mut lg);
                                softmax(&mut lg);
                                lg[data[t] as usize] -= 1.0;
                                lora_bwd(lr_ref, 2, hid, &u, &lg, &mut gl, None, &mut du);
                            }
                            gl
                        })
                    })
                    .collect();
                for hh in hsd {
                    for (a, c) in g.iter_mut().zip(hh.join().unwrap()) {
                        *a += c;
                    }
                }
            });
            let inv = 1.0 / b.len() as f32;
            for v in g.iter_mut() {
                *v *= inv;
            }
            let mut p = std::mem::take(&mut lora.p);
            adam.step(&mut p, &g, cosine(step, total, o.lr));
            lora.p = p;
            step += 1;
        }
    }
    lora
}

// ------------------------------------------------------------------------------------------------ container

fn pack_gru(base: &GruBase, data: &[u8], lora: Option<(&Quantized, &Lora)>, payload: &[u8]) -> Vec<u8> {
    let mut o = b"NCz".to_vec();
    o.push(5);
    o.extend_from_slice(&crc32(data).to_le_bytes());
    o.extend_from_slice(&base.fingerprint().to_le_bytes());
    put_varint(&mut o, data.len() as u64);
    match lora {
        None => o.extend_from_slice(&[0, 0]),
        Some((qz, l)) => {
            o.push(qz.rank as u8);
            o.push(qz.qbits);
            for (ti, &(_, len)) in l.tensors().iter().enumerate() {
                if len > 0 {
                    o.extend_from_slice(&qz.scales[ti].to_le_bytes());
                }
            }
            let lb = encode_lora(qz, l);
            put_varint(&mut o, lb.len() as u64);
            o.extend_from_slice(&lb);
        }
    }
    o.extend_from_slice(payload);
    o
}

pub struct GruEncOpts {
    pub ranks: Vec<usize>, // 0 = base model only
    pub qbits: Vec<u8>,
    pub epochs: usize,
    pub batch: usize,
    pub lr: f32,
    pub seed: u64,
    pub verbose: bool,
}

pub fn compress_gru(base: &GruBase, data: &[u8], o: &GruEncOpts) -> Vec<u8> {
    let mut raw = b"NCz".to_vec();
    raw.push(0);
    raw.extend_from_slice(&crc32(data).to_le_bytes());
    raw.extend_from_slice(data);
    let mut best = raw;
    let raw_len = best.len();
    if o.verbose {
        eprintln!("  candidate raw: {raw_len} bytes");
    }
    let mut consider = |cand: Vec<u8>, what: &str| {
        if o.verbose {
            eprintln!("  candidate {what}: {} bytes", cand.len());
        }
        if cand.len() < best.len() {
            best = cand;
        }
    };
    let st = run_states(base, data); // one pass of the recurrence; every candidate below reuses it
    for &rank in &o.ranks {
        if rank == 0 {
            let p = encode_from_states(base, &st, None, data);
            consider(pack_gru(base, data, None, &p), "base only");
            continue;
        }
        let t = GruTune { rank, epochs: o.epochs, batch: o.batch, lr: o.lr, seed: 1234 + rank as u64 + 1000 * o.seed };
        let lora = finetune_gru(base, &st, data, &t);
        for &qb in &o.qbits {
            let qz = quantize(&lora, qb);
            let dq = dequantize(base.lora_cfg(), &qz);
            let p = encode_from_states(base, &st, Some(&dq), data);
            let full = pack_gru(base, data, Some((&qz, &dq)), &p);
            let what = format!("rank {rank} mask 4 q{qb}: adapters {} B + payload {} B", full.len() - p.len(), p.len());
            consider(full, &what);
        }
    }
    best
}

pub fn decompress_gru(base: &GruBase, b: &[u8]) -> Result<Vec<u8>, String> {
    if b.len() < 8 || &b[..3] != b"NCz" {
        return Err("not an NCz file".into());
    }
    let crc = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let out = match b[3] {
        0 => b[8..].to_vec(),
        5 => {
            let mut pos = 8;
            let fp = u32::from_le_bytes(b.get(pos..pos + 4).ok_or("truncated")?.try_into().unwrap());
            pos += 4;
            if fp != base.fingerprint() {
                return Err("base model mismatch (file was made with a different base model)".into());
            }
            let n = get_varint(b, &mut pos)? as usize;
            let rank = *b.get(pos).ok_or("truncated")? as usize;
            let qbits = *b.get(pos + 1).ok_or("truncated")?;
            pos += 2;
            let lora = if rank > 0 {
                if !(2..=8).contains(&qbits) {
                    return Err("bad qbits".into());
                }
                let cfg = base.lora_cfg();
                let mut scales = [0f32; 6];
                for (ti, &(_, len)) in Lora::zeros(cfg, rank, 4).tensors().iter().enumerate() {
                    if len > 0 {
                        scales[ti] = f32::from_le_bytes(b.get(pos..pos + 4).ok_or("truncated")?.try_into().unwrap());
                        pos += 4;
                    }
                }
                let ll = get_varint(b, &mut pos)? as usize;
                let lb = b.get(pos..pos + ll).ok_or("truncated lora")?;
                pos += ll;
                Some(decode_lora(cfg, rank, 4, qbits, scales, lb))
            } else {
                None
            };
            decode_stream_gru(base, lora.as_ref(), &b[pos..], n)
        }
        _ => return Err("not a GRU-coded file".into()),
    };
    if crc32(&out) != crc {
        return Err("checksum mismatch: the decoded data is not the original".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_with_and_without_adapters() {
        let base = GruBase::random(24, 5);
        let mut data = Vec::new();
        for i in 0..500 {
            data.extend_from_slice(format!("line {} of the recurrent test\n", i % 13).as_bytes());
        }
        let o = GruEncOpts { ranks: vec![0, 1, 2], qbits: vec![4, 6], epochs: 3, batch: 64, lr: 5e-3, seed: 0, verbose: false };
        let c = compress_gru(&base, &data, &o);
        assert!(c.len() < data.len());
        assert_eq!(decompress_gru(&base, &c).unwrap(), data);
        // an adapter-coded file round-trips too (force it: no base-only candidate)
        let o2 = GruEncOpts { ranks: vec![2], qbits: vec![8], ..o };
        let c2 = compress_gru(&base, &data, &o2);
        assert_eq!(c2[3], 5);
        assert_eq!(decompress_gru(&base, &c2).unwrap(), data);
        let mut bad = c2.clone();
        bad[5] ^= 1;
        assert!(decompress_gru(&base, &bad).is_err());
        let rnd: Vec<u8> = (0..400u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        assert_eq!(decompress_gru(&base, &compress_gru(&base, &rnd, &o2)).unwrap(), rnd);
    }

    #[test]
    fn the_output_adapter_reduces_the_training_loss() {
        let base = GruBase::random(24, 9);
        let data: Vec<u8> = b"abracadabra alakazam ".repeat(60);
        let l0 = evaluate_gru(&base, &[&data])[0];
        let lora = finetune_gru(&base, &run_states(&base, &data), &data, &GruTune { rank: 2, epochs: 6, batch: 64, lr: 1e-2, seed: 1 });
        let (mut s, mut pr) = (GruScratch::new(24, 2), Predictors::new(data.len()));
        let (mut feats, mut cum, mut bits) = ([0u16; NP], [0u32; 257], 0f64);
        for t in 0..data.len() {
            pr.predict(&data[..t], &mut feats);
            base.advance(&mut s, if t > 0 { data[t - 1] as u16 } else { PAD }, &feats);
            let hid = s.h.clone();
            base.logits(&hid, &feats, Some(&lora), &mut s.u, &mut s.lg);
            let total = cum_freqs(&s.lg, &mut cum);
            bits += (total as f64 / (cum[data[t] as usize + 1] - cum[data[t] as usize]) as f64).log2();
            pr.update(&data[..t + 1]);
        }
        assert!(bits < l0, "adapter should reduce the loss: {bits} vs {l0}");
    }
}
