//! Container format, LoRA quantisation and the model-driven arithmetic coder.
//!
//! File = "NCz" | mode | crc32 of the original (u32 LE) | ...
//!   mode 0: raw bytes follow (incompressible input; output is the input + 8 bytes)
//!   mode 2: base-fingerprint u32 | len varint | rank u8 | qbits u8 | layer-mask u8
//!           [rank>0: one f32 scale per non-empty tensor | lora_len varint | quantised LoRA (range coded)]
//!           payload (range coded with the base+LoRA model, mixed with an order-0 escape model)
//!   mode 3: base-fingerprint u32 | len varint | rank u8 | layer-mask u8 | every u8 | lr f32 LE
//!           payload; the LoRA is *not* transmitted: encoder and decoder both start from the same seeded
//!           adapter and update it by Adam after every `every` coded bytes ("online adaptation")
//!   mode 4: as mode 2 (with rank > 0) and, after the LoRA, every u8 | lr f32 LE; the transmitted adapter is the
//!           starting point of online adaptation ("hybrid")
//! The decoder recomputes the CRC-32 of its output and refuses a mismatch.

use crate::ckpt::{Ckpt, Reader, Snapshot};
use crate::mix::{FileMix, FILE_ORDER};
use crate::model::{cum_freqs, Lora, TOT};
use crate::net::{records, Net};
use crate::rc::*;
use crate::train::{finetune, TuneOpts};
use std::path::{Path, PathBuf};

pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub fn get_varint(b: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    let mut sh = 0;
    loop {
        let x = *b.get(*pos).ok_or("truncated header")?;
        *pos += 1;
        v |= ((x & 0x7f) as u64) << sh;
        if x & 0x80 == 0 {
            return Ok(v);
        }
        sh += 7;
        if sh > 63 {
            return Err("bad varint".into());
        }
    }
}

/// CRC-32 (IEEE 802.3, reflected, as in zlib/PNG).
pub fn crc32(data: &[u8]) -> u32 {
    const fn table() -> [u32; 256] {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    }
    const T: [u32; 256] = table();
    let mut c = !0u32;
    for &b in data {
        c = T[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

pub struct Quantized {
    pub rank: usize,
    pub mask: u8,
    pub qbits: u8,
    pub scales: [f32; 6],
    pub q: Vec<i8>, // same layout as Lora::p
}

fn qmax(qbits: u8) -> i32 {
    (1 << (qbits - 1)) - 1
}

pub fn quantize(l: &Lora, qbits: u8) -> Quantized {
    let qm = qmax(qbits);
    let mut scales = [0f32; 6];
    let mut q = vec![0i8; l.p.len()];
    for (ti, &(off, len)) in l.tensors().iter().enumerate() {
        let t = &l.p[off..off + len];
        let mx = t.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let sc = mx / qm as f32;
        scales[ti] = sc;
        if sc > 0.0 {
            for (d, &v) in q[off..off + len].iter_mut().zip(t) {
                *d = (v / sc).round().clamp(-(qm as f32), qm as f32) as i8;
            }
        }
    }
    Quantized { rank: l.rank, mask: l.mask, qbits, scales, q }
}

pub fn dequantize(dims: [(usize, usize); 3], qz: &Quantized) -> Lora {
    let mut l = Lora::zeros_dims(dims, qz.rank, qz.mask);
    for (ti, &(off, len)) in l.tensors().iter().enumerate() {
        for i in off..off + len {
            l.p[i] = qz.q[i] as f32 * qz.scales[ti];
        }
    }
    l
}

pub fn encode_lora(qz: &Quantized, l: &Lora) -> Vec<u8> {
    let n = 2 * qmax(qz.qbits) as usize + 1;
    let off = qmax(qz.qbits);
    let mut models = [Adaptive::new(n), Adaptive::new(n)]; // A-type, B-type
    let mut e = Encoder::new();
    for (ti, &(o, len)) in l.tensors().iter().enumerate() {
        for &v in &qz.q[o..o + len] {
            models[ti & 1].encode(&mut e, (v as i32 + off) as usize);
        }
    }
    e.finish()
}

pub fn decode_lora(dims: [(usize, usize); 3], rank: usize, mask: u8, qbits: u8, scales: [f32; 6], bytes: &[u8]) -> Lora {
    let n = 2 * qmax(qbits) as usize + 1;
    let off = qmax(qbits);
    let mut models = [Adaptive::new(n), Adaptive::new(n)];
    let mut d = Decoder::new(bytes);
    let mut qz = Quantized { rank, mask, qbits, scales, q: vec![] };
    let proto = Lora::zeros_dims(dims, rank, mask);
    qz.q = vec![0i8; proto.p.len()];
    for (ti, &(o, len)) in proto.tensors().iter().enumerate() {
        for i in o..o + len {
            qz.q[i] = (models[ti & 1].decode(&mut d) as i32 - off) as i8;
        }
    }
    dequantize(dims, &qz)
}

// ------------------------------------------------------------------------------------------------
// Escape: a fixed-share Bayesian mixture of the network and an adaptive order-0 byte model.
//
// If the network is confidently wrong (data unlike its training data) its cost per byte is unbounded
// (limited only by the 2^-22 probability floor). Mixing in an order-0 model with a Bayesian weight keeps
// the total cost within about log2(1/prior) bits of the better of the two, so the worst case is the
// order-0 entropy (at most about 8 bits per byte) instead of the network's. The fixed share alpha lets the
// weight recover when the data changes character. Everything is f64 +, -, *, / and floor, which are
// exactly reproducible; the constants below were fixed before any test data was evaluated.

const ESC_ALPHA: f64 = 1.0 / 1024.0; // fixed share per byte
const ESC_PRIOR_Q: f64 = 1.0 / 64.0; // initial weight of the order-0 model
const ESC_INC: u64 = 16; // count increment of the order-0 model (initial counts are 1)

pub struct Escape {
    counts: [u64; 256],
    n: u64,
    wm: f64, // weight of the network; the order-0 model has 1 - wm
}

impl Escape {
    pub fn new() -> Self {
        Escape { counts: [1; 256], n: 256, wm: 1.0 - ESC_PRIOR_Q }
    }

    /// Mixed cumulative frequencies from the network's (cum_in, total_in); returns the total.
    pub fn mix(&self, cum_in: &[u32; 257], total_in: u32, out: &mut [u32; 257]) -> u32 {
        let scale = (TOT - 256) as f64;
        let (wm, wq) = (self.wm, 1.0 - self.wm);
        let inv_t = 1.0 / total_in as f64;
        let inv_n = 1.0 / self.n as f64;
        out[0] = 0;
        for i in 0..256 {
            let pm = (cum_in[i + 1] - cum_in[i]) as f64 * inv_t;
            let q = self.counts[i] as f64 * inv_n;
            let p = wm * pm + wq * q;
            out[i + 1] = out[i] + 1 + (p * scale) as u32;
        }
        out[256]
    }

    pub fn update(&mut self, b: usize, cum_in: &[u32; 257], total_in: u32) {
        let pm = (cum_in[b + 1] - cum_in[b]) as f64 / total_in as f64;
        let q = self.counts[b] as f64 / self.n as f64;
        let a = self.wm * pm;
        let c = (1.0 - self.wm) * q;
        let w = a / (a + c);
        self.wm = w * (1.0 - ESC_ALPHA) + ESC_ALPHA * 0.5;
        self.counts[b] += ESC_INC;
        self.n += ESC_INC;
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

// ------------------------------------------------------------------------------------------------
// Online adaptation: the adapter is learned while coding and never transmitted.

const ONLINE_SEED: u64 = 0x0A11_CE5E_ED01;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnlineCfg {
    pub rank: usize,
    pub mask: u8,
    /// Adam step after this many coded bytes (gradients are averaged over them)
    pub every: u8,
    pub lr: f32,
}

struct Online {
    lora: Lora,
    cfg: OnlineCfg,
    g: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    pend: usize,
    b1t: f32,
    b2t: f32,
}

/// The seed of the initial online adapter. Fixed by the format, except in builds for the seed study.
fn online_seed() -> u64 {
    #[cfg(feature = "seed-study")]
    if let Ok(s) = std::env::var("LORAPACK_ONLINE_SEED") {
        return ONLINE_SEED + 1000 * s.parse::<u64>().expect("LORAPACK_ONLINE_SEED must be a number");
    }
    ONLINE_SEED
}

impl Online {
    fn new(dims: [(usize, usize); 3], cfg: OnlineCfg) -> Online {
        Online::from(Lora::random_dims(dims, cfg.rank, cfg.mask, online_seed()), cfg)
    }

    /// Start adapting from `lora` (the hybrid mode's transmitted adapter).
    fn from(lora: Lora, cfg: OnlineCfg) -> Online {
        let n = lora.p.len();
        Online { lora, cfg, g: vec![0.0; n], m: vec![0.0; n], v: vec![0.0; n], pend: 0, b1t: 1.0, b2t: 1.0 }
    }

    /// Learn from the byte just coded (`rec` = the record the prediction was made from, `w` holds that forward pass).
    fn observe<N: Net>(&mut self, net: &N, rec: &[N::Elem], target: usize, w: &mut N::Work) {
        net.backward(&self.lora, rec, target, w, &mut self.g);
        self.pend += 1;
        if self.pend < self.cfg.every as usize {
            return;
        }
        let inv = 1.0 / self.pend as f32;
        self.b1t *= 0.9;
        self.b2t *= 0.999;
        let (c1, c2) = (1.0 - self.b1t, 1.0 - self.b2t);
        for i in 0..self.g.len() {
            let g = self.g[i] * inv;
            self.m[i] = 0.9 * self.m[i] + 0.1 * g;
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g;
            self.lora.p[i] -= self.cfg.lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
            self.g[i] = 0.0;
        }
        self.pend = 0;
    }
}

/// The adapter as learned so far and Adam's moments; nothing without online adaptation.
impl Snapshot for Option<Online> {
    fn save(&self, out: &mut Vec<u8>) {
        if let Some(o) = self {
            for v in [&o.lora.p, &o.g, &o.m, &o.v] {
                v.save(out);
            }
            o.pend.save(out);
            o.b1t.save(out);
            o.b2t.save(out);
        }
    }
    fn load(&mut self, r: &mut Reader) {
        if let Some(o) = self {
            for v in [&mut o.lora.p, &mut o.g, &mut o.m, &mut o.v] {
                v.load(r);
            }
            o.pend.load(r);
            o.b1t.load(r);
            o.b2t.load(r);
        }
    }
}

/// How the model is adapted to the file while coding.
pub enum Adapt<'a> {
    None,
    /// transmitted adapters (already dequantized)
    Fixed(&'a Lora),
    Online(OnlineCfg),
    /// online adaptation starting from a transmitted adapter (rank and mask are those of the adapter)
    Hybrid(&'a Lora, OnlineCfg),
    /// online adaptation, mixed with a context model of the file of this order (for long files)
    Mixed(OnlineCfg, u8),
}

fn file_mix_of(a: &Adapt) -> Option<FileMix> {
    match a {
        Adapt::Mixed(_, order) => Some(FileMix::new(*order)),
        _ => None,
    }
}

fn rank_of(a: &Adapt) -> usize {
    match a {
        Adapt::None => 1,
        Adapt::Fixed(l) => l.rank,
        Adapt::Online(c) | Adapt::Mixed(c, _) => c.rank,
        Adapt::Hybrid(l, _) => l.rank,
    }
}

fn online_of<N: Net>(net: &N, a: &Adapt) -> Option<Online> {
    match a {
        Adapt::Online(c) | Adapt::Mixed(c, _) => Some(Online::new(net.lora_dims(), *c)),
        Adapt::Hybrid(l, c) => Some(Online::from(revive(net.lora_dims(), l), *c)),
        _ => None,
    }
}

/// The hybrid mode's starting point. A component whose row of A and column of B were both sent as zeros gets no gradient
/// (each factor's gradient is proportional to the other), so it could never adapt: give its row of A the online mode's
/// initial values. Its column of B is zero, so the predictions before the first update do not change.
fn revive(dims: [(usize, usize); 3], sent: &Lora) -> Lora {
    let mut l = sent.clone();
    let init = Lora::random_dims(dims, l.rank, l.mask, online_seed());
    for li in 0..3 {
        let ((inp, out), r, (ao, bo)) = (l.dims[li], l.r[li], l.offs[li]);
        for k in 0..r {
            let row = ao + k * inp..ao + (k + 1) * inp;
            let dead = l.p[row.clone()].iter().all(|&v| v == 0.0) && (0..out).all(|j| l.p[bo + j * r + k] == 0.0);
            if dead {
                l.p[row.clone()].copy_from_slice(&init.p[row]);
            }
        }
    }
    l
}

/// Range-codes `data` with the network adapted as `ad` says. `recs` holds the records of `net::records(net, data)`
/// if they are at hand; without them the fixed part of the network is run as the file is coded.
pub fn encode_stream<N: Net>(net: &N, ad: Adapt, data: &[u8], recs: Option<&[N::Elem]>) -> Vec<u8> {
    encode_stream_ck(net, ad, data, recs, None).expect("only a checkpoint can stop a run")
}

/// `encode_stream` with checkpoints, for a run without records; None if the checkpoint stopped it.
pub fn encode_stream_ck<N: Net>(net: &N, ad: Adapt, data: &[u8], recs: Option<&[N::Elem]>, mut ck: Option<&mut Ckpt>) -> Option<Vec<u8>> {
    assert!(ck.is_none() || recs.is_none(), "checkpoints are for runs without records");
    let mut w = net.work(rank_of(&ad));
    let width = net.rec_len();
    let mut live = recs.is_none().then(|| (net.trunk(data.len()), vec![N::Elem::default(); width]));
    let (mut cum, mut mixed) = ([0u32; 257], [0u32; 257]);
    let mut esc = Escape::new();
    let mut online = online_of(net, &ad);
    let mut file = file_mix_of(&ad);
    let fixed = if let Adapt::Fixed(l) = &ad { Some(*l) } else { None };
    let mut e = Encoder::new();
    let start = match (&ck, &mut live) {
        (Some(c), Some((tr, _))) => c.resume(&mut [tr, &mut esc, &mut online, &mut file, &mut e]),
        _ => 0,
    };
    for t in start..data.len() {
        let rec: &[N::Elem] = match (&mut live, recs) {
            (Some((tr, buf)), _) => {
                net.step(tr, &data[..t], buf);
                buf
            }
            (None, Some(r)) => &r[t * width..(t + 1) * width],
            (None, None) => unreachable!(),
        };
        let tin = cum_freqs(net.forward(online.as_ref().map(|o| &o.lora).or(fixed), rec, &mut w), &mut cum);
        let mut total = esc.mix(&cum, tin, &mut mixed);
        if let Some(f) = file.as_mut() {
            total = f.mix(&mut mixed, total);
        }
        let b = data[t] as usize;
        e.encode(mixed[b], mixed[b + 1] - mixed[b], total);
        esc.update(b, &cum, tin);
        if let Some(f) = file.as_mut() {
            f.update(data[t]);
        }
        if let Some(o) = online.as_mut() {
            o.observe(net, rec, b, &mut w);
        }
        if let Some((tr, _)) = &mut live {
            net.push(tr, &data[..t + 1]);
            if ck.as_mut().is_some_and(|c| c.tick(t + 1, &[tr, &esc, &online, &file, &e])) {
                return None;
            }
        }
    }
    Some(e.finish())
}

pub fn decode_stream<N: Net>(net: &N, ad: Adapt, payload: &[u8], n: usize) -> Vec<u8> {
    decode_stream_ck(net, ad, payload, n, None).expect("only a checkpoint can stop a run")
}

/// `decode_stream` with checkpoints; None if the checkpoint stopped the run.
pub fn decode_stream_ck<N: Net>(net: &N, ad: Adapt, payload: &[u8], n: usize, mut ck: Option<&mut Ckpt>) -> Option<Vec<u8>> {
    let mut w = net.work(rank_of(&ad));
    let mut tr = net.trunk(n);
    let mut rec = vec![N::Elem::default(); net.rec_len()];
    let (mut cum, mut mixed) = ([0u32; 257], [0u32; 257]);
    let mut esc = Escape::new();
    let mut online = online_of(net, &ad);
    let mut file = file_mix_of(&ad);
    let fixed = if let Adapt::Fixed(l) = &ad { Some(*l) } else { None };
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut d = Decoder::new(payload);
    let start = ck.as_ref().map_or(0, |c| c.resume(&mut [&mut tr, &mut esc, &mut online, &mut file, &mut d, &mut out]));
    for t in start..n {
        net.step(&mut tr, &out, &mut rec);
        let tin = cum_freqs(net.forward(online.as_ref().map(|o| &o.lora).or(fixed), &rec, &mut w), &mut cum);
        let mut total = esc.mix(&cum, tin, &mut mixed);
        if let Some(f) = file.as_mut() {
            total = f.mix(&mut mixed, total);
        }
        let target = d.target(total);
        let sym = mixed.partition_point(|&c| c <= target) - 1;
        d.consume(mixed[sym], mixed[sym + 1] - mixed[sym]);
        esc.update(sym, &cum, tin);
        if let Some(o) = online.as_mut() {
            o.observe(net, &rec, sym, &mut w);
        }
        if let Some(f) = file.as_mut() {
            f.update(sym as u8);
        }
        out.push(sym as u8);
        net.push(&mut tr, &out);
        if ck.as_mut().is_some_and(|c| c.tick(t + 1, &[&tr, &esc, &online, &file, &d, &out])) {
            return None;
        }
    }
    Some(out)
}

/// The output of a single arm for a long file, with checkpoints: the base model alone (`Adapt::None`), online
/// adaptation or the mixed mode. Raw storage if that is smaller. None if the checkpoint stopped the run.
pub fn one_arm_ck<N: Net>(net: &N, data: &[u8], how: Adapt, ck: &mut Ckpt) -> Option<Vec<u8>> {
    let full = match how {
        Adapt::None => net.base_file_ck(data, ck)?,
        Adapt::Online(c) => {
            let p = encode_stream_ck(net, how, data, None, Some(ck))?;
            pack_online(net.fingerprint(), data, &c, &p)
        }
        Adapt::Mixed(c, order) => {
            let p = encode_stream_ck(net, how, data, None, Some(ck))?;
            pack_mixed(net.fingerprint(), data, &c, order, &p)
        }
        Adapt::Fixed(_) | Adapt::Hybrid(..) => panic!("transmitted adapters are fitted first"),
    };
    let raw = pack_raw(data);
    Some(if raw.len() <= full.len() { raw } else { full })
}

fn pack_mixed(fingerprint: u32, data: &[u8], c: &OnlineCfg, order: u8, payload: &[u8]) -> Vec<u8> {
    let mut o = header(7, crc32(data), fingerprint, data.len());
    o.extend_from_slice(&[c.rank as u8, c.mask, c.every]);
    o.extend_from_slice(&c.lr.to_le_bytes());
    o.push(order);
    o.extend_from_slice(payload);
    o
}

fn header(mode: u8, crc: u32, fingerprint: u32, n: usize) -> Vec<u8> {
    let mut o = b"NCz".to_vec();
    o.push(mode);
    o.extend_from_slice(&crc.to_le_bytes());
    if mode != 0 {
        o.extend_from_slice(&fingerprint.to_le_bytes());
        put_varint(&mut o, n as u64);
    }
    o
}

fn pack_raw(data: &[u8]) -> Vec<u8> {
    let mut o = b"NCz".to_vec();
    o.push(0);
    o.extend_from_slice(&crc32(data).to_le_bytes());
    o.extend_from_slice(data);
    o
}

pub(crate) fn pack(fingerprint: u32, data: &[u8], lora: Option<(&Quantized, &Lora)>, payload: &[u8]) -> Vec<u8> {
    let mut o = header(2, crc32(data), fingerprint, data.len());
    match lora {
        None => o.extend_from_slice(&[0, 0, 0]),
        Some((qz, l)) => {
            o.push(qz.rank as u8);
            o.push(qz.qbits);
            o.push(qz.mask);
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

fn pack_online(fingerprint: u32, data: &[u8], c: &OnlineCfg, payload: &[u8]) -> Vec<u8> {
    let mut o = header(3, crc32(data), fingerprint, data.len());
    o.extend_from_slice(&[c.rank as u8, c.mask, c.every]);
    o.extend_from_slice(&c.lr.to_le_bytes());
    o.extend_from_slice(payload);
    o
}

pub struct EncOpts {
    /// ranks to try; 0 means "base model only, no adapters"
    pub ranks: Vec<usize>,
    /// layer masks to try (bit0=W1, bit1=W2, bit2=Wo)
    pub masks: Vec<u8>,
    pub qbits: Vec<u8>,
    pub epochs: usize,
    pub batch: usize,
    pub lr: f32,
    pub l1: f32,
    /// added to the adapter-initialisation seed (the search is repeated with different seeds to measure its variance)
    pub seed: u64,
    /// online-adaptation candidates (adapters learned while coding, not transmitted)
    pub online: Vec<OnlineCfg>,
    /// hybrid candidates: the transmitted adapter of that rank and mask, adapted further while coding
    pub hybrid: Vec<OnlineCfg>,
    /// step size and rate weight of the adapters the hybrid starts from, if they are not those of the sent ones
    pub hybrid_fit: Option<(f32, f32)>,
    /// online settings to also try with a context model of the file mixed in
    pub mixed: Vec<OnlineCfg>,
    /// rate term and quantization-aware bits of the adapter fit (see `TuneOpts`)
    pub rate: f32,
    pub qat: u8,
    pub verbose: bool,
    /// directory in which finished fits and candidates are kept, so that an interrupted search resumes where it
    /// stopped; it belongs to one file and one set of options
    pub cache: Option<PathBuf>,
}

/// Returns the bytes kept under `name`, or makes and keeps them.
fn cached(dir: Option<&Path>, name: &str, make: impl FnOnce() -> Vec<u8>) -> Vec<u8> {
    let Some(dir) = dir else { return make() };
    let path = dir.join(name);
    if let Ok(b) = std::fs::read(&path) {
        return b;
    }
    let b = make();
    let tmp = dir.join(format!("{name}.tmp"));
    // a cache that cannot be written only costs time on the next run
    if std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&tmp, &b)).and_then(|_| std::fs::rename(&tmp, &path)).is_err() {
        eprintln!("warning: could not write {}", path.display());
    }
    b
}

/// How a candidate output was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    Raw,
    /// base model, no adapters
    Base,
    /// transmitted adapters
    Sent,
    Online,
    /// transmitted adapter plus online adaptation
    Hybrid,
    /// online adaptation mixed with a model of the file
    Mixed,
}

pub struct Candidate {
    pub arm: Arm,
    pub what: String,
    pub bytes: Vec<u8>,
}

fn pack_hybrid(fingerprint: u32, data: &[u8], qz: &Quantized, l: &Lora, c: &OnlineCfg, payload: &[u8]) -> Vec<u8> {
    // the header of mode 2 up to the end of the adapter, then the online parameters
    let mut o = pack(fingerprint, data, Some((qz, l)), &[]);
    o[3] = 4;
    o.push(c.every);
    o.extend_from_slice(&c.lr.to_le_bytes());
    o.extend_from_slice(payload);
    o
}

/// Every candidate output for `data`, raw storage first.
pub fn candidates<N: Net>(net: &N, data: &[u8], o: &EncOpts) -> Vec<Candidate> {
    let mut all = Vec::new();
    let mut add = |arm: Arm, what: String, bytes: Vec<u8>| {
        if o.verbose {
            eprintln!("  candidate {what}: {} bytes", bytes.len());
        }
        all.push(Candidate { arm, what, bytes });
    };
    let fp = net.fingerprint();
    let dims = net.lora_dims();
    let dir = o.cache.as_deref();
    let recs = records(net, data);
    let fit = |rank: usize, mask: u8, (lr, rate): (f32, f32)| {
        let t = TuneOpts {
            rank,
            mask,
            epochs: o.epochs,
            batch: o.batch,
            lr,
            l1: o.l1,
            seed: 1234 + rank as u64 + 1000 * o.seed,
            verbose: o.verbose,
            rate,
            qat: o.qat,
        };
        let b = cached(dir, &format!("fit-{rank}-{mask}-{lr}-{rate}"), || {
            finetune(net, data, &recs, &t).p.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        let mut l = Lora::zeros_dims(dims, rank, mask);
        for (v, c) in l.p.iter_mut().zip(b.chunks_exact(4)) {
            *v = f32::from_le_bytes(c.try_into().unwrap());
        }
        l
    };
    // the best transmitted adapter of each (rank, mask): the hybrid candidates start from it
    let mut sent: Vec<(usize, u8, usize, Quantized, Lora)> = Vec::new();
    add(Arm::Raw, "raw".into(), pack_raw(data));
    for &rank in &o.ranks {
        if rank == 0 {
            add(Arm::Base, "base only".into(), cached(dir, "base", || net.base_file(data, &recs)));
            continue;
        }
        for &mask in &o.masks {
            let lora = fit(rank, mask, (o.lr, o.rate));
            let mut best: Option<(usize, Quantized, Lora)> = None;
            for &qb in &o.qbits {
                let qz = quantize(&lora, qb);
                let dq = dequantize(dims, &qz); // the encoder must code with exactly what the decoder will see
                let full = cached(dir, &format!("sent-{rank}-{mask}-{qb}"), || {
                    let p = encode_stream(net, Adapt::Fixed(&dq), data, Some(&recs));
                    pack(fp, data, Some((&qz, &dq)), &p)
                });
                let head = pack(fp, data, Some((&qz, &dq)), &[]).len();
                let what = format!("rank {rank} mask {mask} q{qb}: adapters {head} B + payload {} B", full.len() - head);
                if best.as_ref().is_none_or(|b| full.len() < b.0) {
                    best = Some((full.len(), qz, dq));
                }
                add(Arm::Sent, what, full);
            }
            if let Some((n, qz, dq)) = best {
                sent.push((rank, mask, n, qz, dq));
            }
        }
    }
    for c in &o.online {
        let what = format!("online rank {} mask {} every {} lr {}", c.rank, c.mask, c.every, c.lr);
        let name = format!("online-{}-{}-{}-{}", c.rank, c.mask, c.every, c.lr);
        let full = cached(dir, &name, || {
            pack_online(fp, data, c, &encode_stream(net, Adapt::Online(*c), data, Some(&recs)))
        });
        add(Arm::Online, what, full);
    }
    for c in &o.mixed {
        let what = format!("mixed rank {} mask {} every {} lr {}", c.rank, c.mask, c.every, c.lr);
        let name = format!("mixed-{}-{}-{}-{}", c.rank, c.mask, c.every, c.lr);
        let full = cached(dir, &name, || {
            pack_mixed(fp, data, c, FILE_ORDER, &encode_stream(net, Adapt::Mixed(*c, FILE_ORDER), data, Some(&recs)))
        });
        add(Arm::Mixed, what, full);
    }
    let how = o.hybrid_fit.unwrap_or((o.lr, o.rate));
    let mut start = if o.hybrid_fit.is_none() { sent } else { Vec::new() };
    for c in &o.hybrid {
        if !start.iter().any(|s| s.0 == c.rank && s.1 == c.mask) {
            let qb = o.qbits.last().copied().unwrap_or(6);
            let qz = quantize(&fit(c.rank, c.mask, how), qb);
            let dq = dequantize(dims, &qz);
            start.push((c.rank, c.mask, usize::MAX, qz, dq));
        }
        let (_, _, _, qz, dq) = start.iter().find(|s| s.0 == c.rank && s.1 == c.mask).unwrap();
        let what = format!("hybrid rank {} mask {} every {} lr {}", c.rank, c.mask, c.every, c.lr);
        let name = format!("hybrid-{}-{}-{}-{}", c.rank, c.mask, c.every, c.lr);
        let full = cached(dir, &name, || {
            pack_hybrid(fp, data, qz, dq, c, &encode_stream(net, Adapt::Hybrid(dq, *c), data, Some(&recs)))
        });
        add(Arm::Hybrid, what, full);
    }
    all
}

/// The smallest candidate (the earliest one on a tie).
pub fn compress<N: Net>(net: &N, data: &[u8], o: &EncOpts) -> Vec<u8> {
    let best = candidates(net, data, o).into_iter().min_by_key(|c| c.bytes.len());
    best.expect("raw storage is always a candidate").bytes
}

pub fn decompress<N: Net>(net: &N, b: &[u8]) -> Result<Vec<u8>, String> {
    decompress_ck(net, b, None).map(|d| d.expect("only a checkpoint can stop a run"))
}

/// `decompress` with checkpoints; None if the checkpoint stopped the run.
pub fn decompress_ck<N: Net>(net: &N, b: &[u8], mut ck: Option<&mut Ckpt>) -> Result<Option<Vec<u8>>, String> {
    if b.len() < 8 || &b[..3] != b"NCz" {
        return Err("not an NCz file".into());
    }
    let mode = b[3];
    let crc = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let out = match mode {
        0 => Some(b[8..].to_vec()),
        2..=4 | 7 => {
            let mut pos = 8;
            let fp = u32::from_le_bytes(b.get(pos..pos + 4).ok_or("truncated")?.try_into().unwrap());
            pos += 4;
            if fp != net.fingerprint() {
                return Err("base model mismatch (file was made with a different base model)".into());
            }
            let n = get_varint(b, &mut pos)? as usize;
            if mode == 3 || mode == 7 {
                let h = b.get(pos..pos + 7).ok_or("truncated")?;
                let c = OnlineCfg { rank: h[0] as usize, mask: h[1], every: h[2], lr: f32::from_le_bytes(h[3..7].try_into().unwrap()) };
                if c.rank == 0 || c.rank > 64 || c.every == 0 {
                    return Err("bad online parameters".into());
                }
                if mode == 3 {
                    decode_stream_ck(net, Adapt::Online(c), &b[pos + 7..], n, ck.take())
                } else {
                    let order = *b.get(pos + 7).ok_or("truncated")?;
                    if !(1..=16).contains(&order) {
                        return Err("bad context order".into());
                    }
                    decode_stream_ck(net, Adapt::Mixed(c, order), &b[pos + 8..], n, ck.take())
                }
            } else {
                let rank = *b.get(pos).ok_or("truncated")? as usize;
                let qbits = *b.get(pos + 1).ok_or("truncated")?;
                let mask = *b.get(pos + 2).ok_or("truncated")?;
                pos += 3;
                if rank > 64 {
                    return Err("bad rank".into());
                }
                let lora = if rank > 0 {
                    if !(2..=8).contains(&qbits) {
                        return Err("bad qbits".into());
                    }
                    let mut scales = [0f32; 6];
                    for (ti, &(_, len)) in Lora::zeros_dims(net.lora_dims(), rank, mask).tensors().iter().enumerate() {
                        if len > 0 {
                            scales[ti] = f32::from_le_bytes(b.get(pos..pos + 4).ok_or("truncated")?.try_into().unwrap());
                            pos += 4;
                        }
                    }
                    let ll = get_varint(b, &mut pos)? as usize;
                    let lb = b.get(pos..pos + ll).ok_or("truncated lora")?;
                    pos += ll;
                    Some(decode_lora(net.lora_dims(), rank, mask, qbits, scales, lb))
                } else {
                    None
                };
                if mode == 4 {
                    let h = b.get(pos..pos + 5).ok_or("truncated")?;
                    let c = OnlineCfg { rank, mask, every: h[0], lr: f32::from_le_bytes(h[1..5].try_into().unwrap()) };
                    let l = lora.as_ref().ok_or("hybrid file without an adapter")?;
                    if c.every == 0 {
                        return Err("bad online parameters".into());
                    }
                    decode_stream_ck(net, Adapt::Hybrid(l, c), &b[pos + 5..], n, ck.take())
                } else {
                    let ad = lora.as_ref().map_or(Adapt::None, Adapt::Fixed);
                    decode_stream_ck(net, ad, &b[pos..], n, ck.take())
                }
            }
        }
        1 => return Err("file uses the old format (version 1); recompress it".into()),
        _ => net.decode_base_file(b, ck.take())?,
    };
    let Some(out) = out else { return Ok(None) };
    if crc32(&out) != crc {
        return Err("checksum mismatch: the decoded data is not the original (corrupt file or different machine arithmetic)".into());
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Base, Config};

    fn small_base() -> Base {
        let cfg = Config { k: 4, d: 4, h: 16 };
        let mut base = Base::random(cfg, 3);
        base.build_table();
        base
    }

    #[test]
    fn crc32_known_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn roundtrip_all_modes() {
        let base = small_base();
        let cfg = base.cfg;
        let mut data = Vec::new();
        for i in 0..600 {
            data.extend_from_slice(format!("line {} of the test\n", i % 17).as_bytes());
        }
        let o = EncOpts {
            ranks: vec![0, 2, 4],
            masks: vec![7, 4],
            qbits: vec![4, 8],
            epochs: 3,
            batch: 64,
            lr: 5e-3,
            l1: 0.0,
            seed: 0,
            online: vec![OnlineCfg { rank: 2, mask: 7, every: 4, lr: 3e-3 }],
            hybrid: vec![OnlineCfg { rank: 2, mask: 4, every: 8, lr: 1e-3 }, OnlineCfg { rank: 3, mask: 7, every: 8, lr: 1e-3 }],
            rate: 1.0,
            hybrid_fit: Some((1e-2, 0.5)),
            mixed: vec![OnlineCfg { rank: 1, mask: 4, every: 8, lr: 3e-3 }],
            qat: 0,
            verbose: false,
            cache: None,
        };
        // every candidate of every arm decodes to the input
        let all = candidates(&base, &data, &o);
        for arm in [Arm::Raw, Arm::Base, Arm::Sent, Arm::Online, Arm::Hybrid, Arm::Mixed] {
            assert!(all.iter().any(|c| c.arm == arm), "{arm:?}");
        }
        for c in &all {
            assert_eq!(decompress(&base, &c.bytes).unwrap(), data, "{}", c.what);
        }
        let c = compress(&base, &data, &o);
        assert!(c.len() < data.len());
        assert_eq!(decompress(&base, &c).unwrap(), data);
        // every individual path round-trips
        let lora = finetune(&base, &data, &records(&base, &data), &TuneOpts { rank: 3, mask: 5, epochs: 2, batch: 64, lr: 5e-3, l1: 0.0, seed: 1, verbose: false, rate: 0.0, qat: 0 });
        for qb in [3u8, 6, 8] {
            let qz = quantize(&lora, qb);
            let dq = dequantize(cfg.dims(), &qz);
            let p = encode_stream(&base, Adapt::Fixed(&dq), &data, None);
            let f = pack(base.fingerprint(), &data, Some((&qz, &dq)), &p);
            assert_eq!(decompress(&base, &f).unwrap(), data, "qbits {qb}");
        }
        for oc in [OnlineCfg { rank: 1, mask: 4, every: 1, lr: 1e-2 }, OnlineCfg { rank: 3, mask: 7, every: 16, lr: 3e-3 }] {
            let p = encode_stream(&base, Adapt::Online(oc), &data, None);
            assert_eq!(decompress(&base, &pack_online(base.fingerprint(), &data, &oc, &p)).unwrap(), data, "{oc:?}");
        }
        // empty and random inputs
        assert_eq!(decompress(&base, &compress(&base, &[], &o)).unwrap(), Vec::<u8>::new());
        let rnd: Vec<u8> = (0..500u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        assert_eq!(decompress(&base, &compress(&base, &rnd, &o)).unwrap(), rnd);
    }

    #[test]
    fn rate_term_gives_a_cheaper_adapter() {
        let base = small_base();
        let data: Vec<u8> = b"the quick brown fox jumps over the lazy dog. ".repeat(20);
        let cost = |rate, qat| {
            let t = TuneOpts { rank: 2, mask: 7, epochs: 8, batch: 64, lr: 5e-3, l1: 0.0, seed: 1, verbose: false, rate, qat };
            let qz = quantize(&finetune(&base, &data, &records(&base, &data), &t), 6);
            encode_lora(&qz, &dequantize(base.cfg.dims(), &qz)).len()
        };
        assert!(cost(8.0, 0) < cost(0.0, 0));
        assert!(cost(8.0, 6) < cost(0.0, 6));
    }

    /// An adapter sent as all zeros (what the rate term does when it does not pay off) must still adapt afterwards.
    #[test]
    fn hybrid_adapts_from_a_zero_adapter() {
        let base = small_base();
        let data: Vec<u8> = b"the quick brown fox jumps over the lazy dog. ".repeat(60);
        let zero = Lora::zeros(base.cfg, 2, 7);
        let c = OnlineCfg { rank: 2, mask: 7, every: 4, lr: 1e-2 };
        let fixed = encode_stream(&base, Adapt::Fixed(&zero), &data, None);
        let adapting = encode_stream(&base, Adapt::Hybrid(&zero, c), &data, None);
        assert!(adapting.len() < fixed.len(), "hybrid {} bytes, frozen {}", adapting.len(), fixed.len());
        assert_eq!(decode_stream(&base, Adapt::Hybrid(&zero, c), &adapting, data.len()), data);
    }

    #[test]
    fn checksum_detects_corruption() {
        let base = small_base();
        let data: Vec<u8> = b"the quick brown fox jumps over the lazy dog. ".repeat(40);
        let o = EncOpts { ranks: vec![0], masks: vec![], qbits: vec![], epochs: 1, batch: 64, lr: 5e-3, l1: 0.0, seed: 0, online: vec![], hybrid: vec![], hybrid_fit: None, mixed: vec![], rate: 0.0, qat: 0, verbose: false, cache: None };
        let mut c = compress(&base, &data, &o);
        assert_eq!(decompress(&base, &c).unwrap(), data);
        c[4] ^= 1; // stored CRC no longer matches the (correctly decoded) data
        assert!(decompress(&base, &c).unwrap_err().contains("checksum"));
        let raw = pack_raw(&data);
        let mut r = raw.clone();
        assert_eq!(decompress(&base, &raw).unwrap(), data);
        let last = r.len() - 1;
        r[last] ^= 0xff;
        assert!(decompress(&base, &r).is_err());
    }

    #[test]
    fn escape_bounds_the_worst_case() {
        // A network that is confidently wrong: trained-looking weights are not needed, we only need data whose
        // statistics (a skewed byte distribution with no structure) the random base model does not know.
        let base = small_base();
        let data: Vec<u8> = (0..20_000u32).map(|i| { let h = i.wrapping_mul(2654435761) >> 16; if h % 10 < 8 { 0x41 } else { (h >> 3) as u8 } }).collect();
        let p = encode_stream(&base, Adapt::None, &data, None);
        let h0 = {
            let mut c = [0f64; 256];
            for &b in &data { c[b as usize] += 1.0; }
            -c.iter().filter(|&&v| v > 0.0).map(|&v| v / data.len() as f64 * (v / data.len() as f64).log2()).sum::<f64>()
        };
        let bits = p.len() as f64 * 8.0 / data.len() as f64;
        assert!(bits < h0 + 0.25, "coded {bits:.3} bits/byte, order-0 entropy {h0:.3}");
        assert!(bits < 8.0);
    }
}
