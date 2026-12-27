//! Tries ways of coding long files with the recurrent base, without running the range coder: ideal code lengths.
//!
//!   longfile dump <model.ncr> <file> <limit> <records-out>      run the fixed part once over the first <limit> bytes
//!   longfile run <model.ncr> <records> <file> <variant>...      score variants on the dumped bytes
//!
//! Variants (each prints bits per byte; `mix` and `lin` refer to earlier ones by position, from 0):
//!   on:RANK:MASK:LR:EVERY   online adaptation (RANK 0: no adapter), escape mixture included as in the coder
//!   ppm:ORDER[:DISC:STR]    the context model alone (discount and strength, default 0.8 and 1)
//!   lin:I,J                 linear mixture with a learned, fixed-share weight
//!   mix:I,J[,K]:RATE        geometric mixture with learned weights, one set per length of the deepest context

use lorapack::codec::Escape;
use lorapack::mix::Mixer;
use lorapack::model::{cum_freqs, Lora};
use lorapack::net::Net;
use lorapack::ppm::Ppm;
use lorapack::rec::Rec;
use lorapack::train::Adam;
use std::io::{BufReader, BufWriter, Read, Write};

enum Variant {
    Online { lora: Option<Lora>, adam: Adam, g: Vec<f32>, lr: f32, every: usize, pend: usize, esc: Escape },
    Ppm(Box<Ppm>),
    Lin { a: usize, b: usize, w: f32 },
    Mix { of: Vec<usize>, mixer: Mixer },
}

const SETS: usize = 13;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = Rec::load(&a[2]).unwrap();
    if a[1] == "dump" {
        let data = std::fs::read(&a[3]).unwrap();
        let data = &data[..data.len().min(a[4].parse().unwrap())];
        let mut out = BufWriter::new(std::fs::File::create(&a[5]).unwrap());
        // the predictor tables are sized for the whole (cut) file, as when it is compressed
        let width = model.rec_len();
        let mut tr = model.trunk(data.len());
        let mut rec = vec![0i32; width];
        for t in 0..data.len() {
            model.step(&mut tr, &data[..t], &mut rec);
            model.push(&mut tr, &data[..t + 1]);
            rec.iter().for_each(|v| out.write_all(&v.to_le_bytes()).unwrap());
        }
        return;
    }
    let width = model.rec_len();
    let n = std::fs::metadata(&a[3]).unwrap().len() as usize / (4 * width);
    let data = std::fs::read(&a[4]).unwrap();
    let data = &data[..n];
    let dims = model.lora_dims();
    let mut order_of_first_ppm = None;
    let mut variants: Vec<Variant> = a[5..]
        .iter()
        .enumerate()
        .map(|(vi, spec)| {
            let f: Vec<&str> = spec.split(':').collect();
            let idx = |s: &str| s.split(',').map(|v| v.parse::<usize>().unwrap()).inspect(|&i| assert!(i < vi)).collect::<Vec<_>>();
            match f[0] {
                "on" => {
                    let (rank, mask): (usize, u8) = (f[1].parse().unwrap(), f[2].parse().unwrap());
                    let lora = (rank > 0).then(|| Lora::random_dims(dims, rank, mask, 0x0A11_CE5E_ED01));
                    let len = lora.as_ref().map_or(0, |l| l.p.len());
                    let (lr, every) = (f[3].parse().unwrap(), f[4].parse().unwrap());
                    Variant::Online { lora, adam: Adam::new(len), g: vec![0.0; len], lr, every, pend: 0, esc: Escape::new() }
                }
                "ppm" => {
                    order_of_first_ppm.get_or_insert(vi);
                    let mut p = Ppm::new(f[1].parse().unwrap(), 1 << 27);
                    if f.len() == 4 {
                        (p.discount, p.strength) = (f[2].parse().unwrap(), f[3].parse().unwrap());
                    }
                    Variant::Ppm(Box::new(p))
                }
                "lin" => {
                    let i = idx(f[1]);
                    Variant::Lin { a: i[0], b: i[1], w: 0.5 }
                }
                "mix" => {
                    let of = idx(f[1]);
                    let init = vec![1.0 / of.len() as f32 + 0.1; of.len()];
                    Variant::Mix { mixer: Mixer::new(SETS, &init, f[2].parse().unwrap()), of }
                }
                _ => panic!("unknown variant {spec}"),
            }
        })
        .collect();

    let mut input = BufReader::with_capacity(1 << 22, std::fs::File::open(&a[3]).unwrap());
    let mut raw = vec![0u8; 4 * width];
    let mut rec = vec![0i32; width];
    let mut work = model.work(8);
    let mut dist = vec![[0f32; 256]; variants.len()];
    let mut bits = vec![0f64; variants.len()];
    let (mut cum, mut mixed) = ([0u32; 257], [0u32; 257]);
    for t in 0..n {
        input.read_exact(&mut raw).unwrap();
        for (v, c) in rec.iter_mut().zip(raw.chunks_exact(4)) {
            *v = i32::from_le_bytes(c.try_into().unwrap());
        }
        let y = data[t] as usize;
        let mut depth = 0;
        for v in 0..variants.len() {
            let (done, rest) = dist.split_at_mut(v);
            let out = &mut rest[0];
            match &mut variants[v] {
                Variant::Online { lora, adam, g, lr, every, pend, esc } => {
                    let tin = cum_freqs(model.forward(lora.as_ref(), &rec, &mut work), &mut cum);
                    let total = esc.mix(&cum, tin, &mut mixed);
                    for s in 0..256 {
                        out[s] = (mixed[s + 1] - mixed[s]) as f32 / total as f32;
                    }
                    esc.update(y, &cum, tin);
                    if let Some(l) = lora {
                        model.backward(l, &rec, y, &mut work, g);
                        *pend += 1;
                        if *pend == *every {
                            let inv = 1.0 / *pend as f32;
                            g.iter_mut().for_each(|x| *x *= inv);
                            adam.step(&mut l.p, g, *lr);
                            g.fill(0.0);
                            *pend = 0;
                        }
                    }
                }
                Variant::Ppm(p) => {
                    p.predict(out);
                    if order_of_first_ppm == Some(v) {
                        depth = p.deepest.min(SETS - 1);
                    }
                    p.update(data[t]);
                }
                Variant::Lin { a, b, w } => {
                    let (pa, pb) = (&done[*a], &done[*b]);
                    for s in 0..256 {
                        out[s] = *w * pa[s] + (1.0 - *w) * pb[s];
                    }
                    let post = *w * pa[y] / out[y];
                    *w = post * (1.0 - 1.0 / 256.0) + 0.5 / 256.0;
                }
                Variant::Mix { of, mixer } => {
                    let experts: Vec<&[f32; 256]> = of.iter().map(|&i| &done[i]).collect();
                    out.copy_from_slice(mixer.mix(depth, &experts));
                    mixer.update(y);
                }
            }
            // the coder gives every byte a frequency of at least 1 in 2^22
            bits[v] -= (out[y].max(1.0 / (1u32 << 22) as f32) as f64).log2();
        }
    }
    for (spec, b) in a[5..].iter().zip(&bits) {
        println!("{spec}\t{:.4}", b / n as f64);
    }
}
