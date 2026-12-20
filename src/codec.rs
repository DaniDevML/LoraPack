//! Container format, LoRA quantisation and the model-driven arithmetic coder.
//!
//! File = "NCz" | mode
//!   mode 0: raw bytes follow (incompressible input)
//!   mode 1: base-fingerprint u32 | len varint | rank u8 | qbits u8 | layer-mask u8
//!           [rank>0: one f32 scale per non-empty tensor | lora_len varint | quantised LoRA (range coded)]
//!           payload (range coded with the base+LoRA model)

use crate::model::*;
use crate::pred::{Predictors, NP};
use crate::rc::*;
use crate::train::{finetune, TuneOpts};

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn get_varint(b: &[u8], pos: &mut usize) -> Result<u64, String> {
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

pub fn dequantize(cfg: Config, qz: &Quantized) -> Lora {
    let mut l = Lora::zeros(cfg, qz.rank, qz.mask);
    for (ti, &(off, len)) in l.tensors().iter().enumerate() {
        for i in off..off + len {
            l.p[i] = qz.q[i] as f32 * qz.scales[ti];
        }
    }
    l
}

fn encode_lora(qz: &Quantized, l: &Lora) -> Vec<u8> {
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

fn decode_lora(cfg: Config, rank: usize, mask: u8, qbits: u8, scales: [f32; 6], bytes: &[u8]) -> Lora {
    let n = 2 * qmax(qbits) as usize + 1;
    let off = qmax(qbits);
    let mut models = [Adaptive::new(n), Adaptive::new(n)];
    let mut d = Decoder::new(bytes);
    let mut qz = Quantized { rank, mask, qbits, scales, q: vec![] };
    let proto = Lora::zeros(cfg, rank, mask);
    qz.q = vec![0i8; proto.p.len()];
    for (ti, &(o, len)) in proto.tensors().iter().enumerate() {
        for i in o..o + len {
            qz.q[i] = (models[ti & 1].decode(&mut d) as i32 - off) as i8;
        }
    }
    dequantize(cfg, &qz)
}

pub fn encode_stream(base: &Base, lora: Option<&Lora>, data: &[u8]) -> Vec<u8> {
    let mut s = Scratch::new(base.cfg, lora.map_or(1, |l| l.rank));
    let mut ctx = vec![0u16; base.cfg.slots()];
    let mut feats = [0u16; NP];
    let mut pr = Predictors::new(data.len());
    let mut cum = [0u32; 257];
    let mut e = Encoder::new();
    for t in 0..data.len() {
        pr.predict(&data[..t], &mut feats);
        make_tokens(data, t, base.cfg.k, &feats, &mut ctx);
        forward(base, lora, &ctx, &mut s);
        let total = cum_freqs(&s.lg, &mut cum);
        let b = data[t] as usize;
        e.encode(cum[b], cum[b + 1] - cum[b], total);
        pr.update(&data[..t + 1]);
    }
    e.finish()
}

pub fn decode_stream(base: &Base, lora: Option<&Lora>, payload: &[u8], n: usize) -> Vec<u8> {
    let mut s = Scratch::new(base.cfg, lora.map_or(1, |l| l.rank));
    let mut ctx = vec![0u16; base.cfg.slots()];
    let mut feats = [0u16; NP];
    let mut pr = Predictors::new(n);
    let mut cum = [0u32; 257];
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut d = Decoder::new(payload);
    for t in 0..n {
        pr.predict(&out, &mut feats);
        make_tokens(&out, t, base.cfg.k, &feats, &mut ctx);
        forward(base, lora, &ctx, &mut s);
        let total = cum_freqs(&s.lg, &mut cum);
        let target = d.target(total);
        let sym = cum.partition_point(|&c| c <= target) - 1;
        d.consume(cum[sym], cum[sym + 1] - cum[sym]);
        out.push(sym as u8);
        pr.update(&out);
    }
    out
}

fn pack(base: &Base, n: usize, lora: Option<(&Quantized, &Lora)>, payload: &[u8]) -> Vec<u8> {
    let mut o = b"NCz".to_vec();
    o.push(1);
    o.extend_from_slice(&base.fingerprint().to_le_bytes());
    put_varint(&mut o, n as u64);
    match lora {
        None => {
            o.push(0);
            o.push(0);
            o.push(0);
        }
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
    pub verbose: bool,
}

pub fn compress(base: &Base, data: &[u8], o: &EncOpts) -> Vec<u8> {
    let mut best: Vec<u8> = {
        let mut r = b"NCz".to_vec();
        r.push(0);
        r.extend_from_slice(data);
        r
    };
    let mut consider = |cand: Vec<u8>, what: &str| {
        if o.verbose {
            eprintln!("  candidate {what}: {} bytes", cand.len());
        }
        if cand.len() < best.len() {
            best = cand;
        }
    };
    for &rank in &o.ranks {
        if rank == 0 {
            let p = encode_stream(base, None, data);
            consider(pack(base, data.len(), None, &p), "base only");
            continue;
        }
        for &mask in &o.masks {
            let t = TuneOpts { rank, mask, epochs: o.epochs, batch: o.batch, lr: o.lr, l1: o.l1, seed: 1234 + rank as u64, verbose: o.verbose };
            let lora = finetune(base, data, &t);
            for &qb in &o.qbits {
                let qz = quantize(&lora, qb);
                let dq = dequantize(base.cfg, &qz); // the encoder must code with exactly what the decoder will see
                let p = encode_stream(base, Some(&dq), data);
                let full = pack(base, data.len(), Some((&qz, &dq)), &p);
                let what = format!("rank {rank} mask {mask} q{qb}: adapters {} B + payload {} B", full.len() - p.len(), p.len());
                consider(full, &what);
            }
        }
    }
    best
}

pub fn decompress(base: &Base, b: &[u8]) -> Result<Vec<u8>, String> {
    if b.len() < 4 || &b[..3] != b"NCz" {
        return Err("not an NCz file".into());
    }
    if b[3] == 0 {
        return Ok(b[4..].to_vec());
    }
    if b[3] != 1 {
        return Err("unknown mode".into());
    }
    let mut pos = 4;
    let fp = u32::from_le_bytes(b.get(pos..pos + 4).ok_or("truncated")?.try_into().unwrap());
    pos += 4;
    if fp != base.fingerprint() {
        return Err("base model mismatch (file was made with a different base model)".into());
    }
    let n = get_varint(b, &mut pos)? as usize;
    let rank = *b.get(pos).ok_or("truncated")? as usize;
    let qbits = *b.get(pos + 1).ok_or("truncated")?;
    let mask = *b.get(pos + 2).ok_or("truncated")?;
    pos += 3;
    let lora = if rank > 0 {
        if !(2..=8).contains(&qbits) {
            return Err("bad qbits".into());
        }
        let mut scales = [0f32; 6];
        for (ti, &(_, len)) in Lora::zeros(base.cfg, rank, mask).tensors().iter().enumerate() {
            if len > 0 {
                scales[ti] = f32::from_le_bytes(b.get(pos..pos + 4).ok_or("truncated")?.try_into().unwrap());
                pos += 4;
            }
        }
        let ll = get_varint(b, &mut pos)? as usize;
        let lb = b.get(pos..pos + ll).ok_or("truncated lora")?;
        pos += ll;
        Some(decode_lora(base.cfg, rank, mask, qbits, scales, lb))
    } else {
        None
    };
    Ok(decode_stream(base, lora.as_ref(), &b[pos..], n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_modes() {
        let cfg = Config { k: 4, d: 4, h: 16 };
        let mut base = Base::random(cfg, 3);
        base.build_table();
        let mut data = Vec::new();
        for i in 0..600 {
            data.extend_from_slice(format!("line {} of the test\n", i % 17).as_bytes());
        }
        let o = EncOpts { ranks: vec![0, 2, 4], masks: vec![7, 4], qbits: vec![4, 8], epochs: 3, batch: 64, lr: 5e-3, l1: 0.0, verbose: false };
        let c = compress(&base, &data, &o);
        assert!(c.len() < data.len());
        assert_eq!(decompress(&base, &c).unwrap(), data);
        // every individual path round-trips
        let lora = finetune(&base, &data, &TuneOpts { rank: 3, mask: 5, epochs: 2, batch: 64, lr: 5e-3, l1: 0.0, seed: 1, verbose: false });
        for qb in [3u8, 6, 8] {
            let qz = quantize(&lora, qb);
            let dq = dequantize(cfg, &qz);
            let p = encode_stream(&base, Some(&dq), &data);
            let f = pack(&base, data.len(), Some((&qz, &dq)), &p);
            assert_eq!(decompress(&base, &f).unwrap(), data, "qbits {qb}");
        }
        // empty and random inputs
        assert_eq!(decompress(&base, &compress(&base, &[], &o)).unwrap(), Vec::<u8>::new());
        let rnd: Vec<u8> = (0..500u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        assert_eq!(decompress(&base, &compress(&base, &rnd, &o)).unwrap(), rnd);
    }
}
