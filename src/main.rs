use lorapack::codec::*;
use lorapack::model::*;
use lorapack::train::*;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

const USAGE: &str = "usage:
  lorapack train-base <file|dir>... --out base.ncb [--list paths.txt --file-cap 400000 --k 16 --d 16 --h 256 --steps 3000 --batch 512 --lr 0.003 --max-bytes 20000000]
  lorapack compress   <in> <out> --base base.ncb [--ranks 0,2,4 --masks 7 --qbits 4,6,8 --epochs 30 --batch 128 --lr 0.005 --l1 0]
      ranks: LoRA ranks to try (0 = base model only); masks: bitmask of adapted layers (1=W1, 2=W2, 4=Wo)
  lorapack decompress <in> <out> --base base.ncb";

fn parse(args: &[String]) -> (Vec<String>, HashMap<String, String>) {
    let (mut pos, mut opt) = (vec![], HashMap::new());
    let mut i = 0;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            opt.insert(k.to_string(), args.get(i + 1).cloned().unwrap_or_default());
            i += 2;
        } else {
            pos.push(args[i].clone());
            i += 1;
        }
    }
    (pos, opt)
}

fn get<T: std::str::FromStr>(o: &HashMap<String, String>, k: &str, d: T) -> T {
    o.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn list(o: &HashMap<String, String>, k: &str, d: &str) -> Vec<usize> {
    o.get(k).map_or(d, |s| s.as_str()).split(',').filter_map(|v| v.trim().parse().ok()).collect()
}

fn collect(p: &Path, out: &mut Vec<Vec<u8>>, budget: &mut usize) {
    if *budget == 0 {
        return;
    }
    if p.is_dir() {
        if let Ok(rd) = std::fs::read_dir(p) {
            let mut es: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            es.sort();
            for e in es {
                collect(&e, out, budget);
            }
        }
    } else if let Ok(mut b) = std::fs::read(p) {
        b.truncate(*budget);
        *budget -= b.len();
        if !b.is_empty() {
            out.push(b);
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (pos, o) = parse(&args);
    let cmd = pos.first().map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "train-base" => {
            let out = o.get("out").ok_or("--out required")?;
            let mut docs = vec![];
            let mut budget: usize = get(&o, "max-bytes", 20_000_000);
            if let Some(l) = o.get("list") {
                let cap: usize = get(&o, "file-cap", 400_000);
                for line in std::fs::read_to_string(l).map_err(|e| e.to_string())?.lines() {
                    let mut one = vec![];
                    let mut b = cap.min(budget);
                    collect(Path::new(line.trim()), &mut one, &mut b);
                    budget -= cap.min(budget) - b;
                    docs.extend(one);
                }
            }
            for p in &pos[1..] {
                collect(Path::new(p), &mut docs, &mut budget);
            }
            let total: usize = docs.iter().map(|d| d.len()).sum();
            eprintln!("corpus: {} files, {} bytes, {} threads", docs.len(), total, num_threads());
            let cfg = Config { k: get(&o, "k", 16), d: get(&o, "d", 16), h: get(&o, "h", 256) };
            let bo = BaseOpts { cfg, steps: get(&o, "steps", 3000), batch: get(&o, "batch", 512), lr: get(&o, "lr", 3e-3), seed: 42 };
            let docs = make_docs(docs);
            let base = train_base(&docs, &bo);
            base.save(out).map_err(|e| e.to_string())?;
            eprintln!("saved {out} (fingerprint {:08x})", base.fingerprint());
        }
        "compress" | "decompress" => {
            if pos.len() < 3 {
                return Err(USAGE.into());
            }
            let base = Base::load(o.get("base").ok_or("--base required")?)?;
            let input = std::fs::read(&pos[1]).map_err(|e| format!("{}: {e}", pos[1]))?;
            let t0 = Instant::now();
            let out = if cmd == "compress" {
                let eo = EncOpts {
                    ranks: list(&o, "ranks", "0,2,4"),
                    masks: list(&o, "masks", "7").into_iter().map(|v| v as u8).collect(),
                    qbits: list(&o, "qbits", "4,6,8").into_iter().map(|v| v as u8).collect(),
                    epochs: get(&o, "epochs", 30),
                    batch: get(&o, "batch", 128),
                    lr: get(&o, "lr", 5e-3),
                    l1: get(&o, "l1", 0.0),
                    verbose: true,
                };
                let c = compress(&base, &input, &eo);
                eprintln!(
                    "{} -> {} bytes ({:.3} bits/byte, ratio {:.2}x) in {:.1}s",
                    input.len(),
                    c.len(),
                    c.len() as f64 * 8.0 / input.len().max(1) as f64,
                    input.len() as f64 / c.len() as f64,
                    t0.elapsed().as_secs_f32()
                );
                c
            } else {
                let d = decompress(&base, &input)?;
                let s = t0.elapsed().as_secs_f32();
                eprintln!("{} -> {} bytes in {:.2}s ({:.0} KB/s)", input.len(), d.len(), s, d.len() as f32 / 1024.0 / s.max(1e-6));
                d
            };
            std::fs::write(&pos[2], out).map_err(|e| e.to_string())?;
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
