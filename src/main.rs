use lorapack::codec::*;
use lorapack::gru::*;
use lorapack::q8::*;
use lorapack::model::*;
use lorapack::train::*;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

const USAGE: &str = "usage:
  lorapack train-base <file|dir>... --out base.ncb [--list paths.txt --file-cap 400000 --k 16 --d 16 --h 256 --steps 3000 --batch 512 --lr 0.003 --max-bytes 20000000 --val dir --eval-every 5000]
      each input file is one training document; --val files are measured (bits/byte) but never trained on
  lorapack eval <file|dir>... --base base.ncb      ideal code length of each file (no adapters), grouped by parent directory
  lorapack compress   <in> <out> --base base.ncb [--ranks 0,2,4 --masks 7 --qbits 4,6,8 --epochs 30 --batch 128 --lr 0.005 --l1 0 --seed 0 --online rank:mask:lr:every,...]
      --online adds candidates whose adapter is learned while coding (not transmitted), e.g. --online 1:7:0.003:4
      ranks: LoRA ranks to try (0 = base model only); masks: bitmask of adapted layers (1=W1, 2=W2, 4=Wo)
  lorapack decompress <in> <out> --base base.ncb
  the --base file selects the model family (detected from its header):
      MLP (NCB1, default)  the shared base of the paper, all of the above
      GRU (NCG1)           recurrent base; compress searches output-layer adapters only (--ranks 0,1,2 --qbits 4,5,6 --epochs 15 --seed)
      int8 (NCQ1)          integer-only base, no adapters; compress --blocks N --threads N (independent blocks coded in parallel)
  see docs/recurrent-base.md, docs/int8-gpu.md";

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

/// "rank:mask:lr:every,..." -> online-adaptation candidates
fn parse_online(s: &str) -> Result<Vec<OnlineCfg>, String> {
    let mut v = vec![];
    for item in s.split(',').filter(|x| !x.trim().is_empty()) {
        let f: Vec<&str> = item.trim().split(':').collect();
        if f.len() != 4 {
            return Err(format!("--online expects rank:mask:lr:every, got '{item}'"));
        }
        let bad = |w: &str| format!("--online: bad {w} in '{item}'");
        v.push(OnlineCfg {
            rank: f[0].parse().map_err(|_| bad("rank"))?,
            mask: f[1].parse().map_err(|_| bad("mask"))?,
            lr: f[2].parse().map_err(|_| bad("lr"))?,
            every: f[3].parse().map_err(|_| bad("every"))?,
        });
    }
    Ok(v)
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

/// Every file under `p`, in sorted order, with its path.
fn read_tree(p: &Path, out: &mut Vec<(String, Vec<u8>)>) {
    if p.is_dir() {
        if let Ok(rd) = std::fs::read_dir(p) {
            let mut es: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            es.sort();
            for e in es {
                read_tree(&e, out);
            }
        }
    } else if let Ok(b) = std::fs::read(p) {
        if !b.is_empty() {
            out.push((p.to_string_lossy().into_owned(), b));
        }
    }
}

/// Bits per byte of each file and of each suite (= parent directory name) under `base`, from ideal code lengths.
fn report(base: &Base, files: Vec<(String, Vec<u8>)>, per_file: bool) -> f64 {
    let names: Vec<String> = files.iter().map(|(p, _)| p.clone()).collect();
    let docs = make_docs(files.into_iter().map(|(_, b)| b).collect());
    let bits = evaluate(base, &docs);
    let sizes: Vec<usize> = docs.iter().map(|d| d.bytes.len()).collect();
    summarize(&names, &sizes, &bits, per_file)
}

fn report_gru(base: &GruBase, files: Vec<(String, Vec<u8>)>, per_file: bool) -> f64 {
    let names: Vec<String> = files.iter().map(|(p, _)| p.clone()).collect();
    let sizes: Vec<usize> = files.iter().map(|(_, b)| b.len()).collect();
    let data: Vec<&[u8]> = files.iter().map(|(_, b)| b.as_slice()).collect();
    let bits = evaluate_gru(base, &data);
    summarize(&names, &sizes, &bits, per_file)
}

fn report_q8(base: &Q8, files: Vec<(String, Vec<u8>)>, per_file: bool) -> f64 {
    let names: Vec<String> = files.iter().map(|(p, _)| p.clone()).collect();
    let sizes: Vec<usize> = files.iter().map(|(_, b)| b.len()).collect();
    let data: Vec<&[u8]> = files.iter().map(|(_, b)| b.as_slice()).collect();
    let bits = evaluate_q8(base, &data);
    summarize(&names, &sizes, &bits, per_file)
}

fn summarize(names: &[String], sizes: &[usize], bits: &[f64], per_file: bool) -> f64 {
    let mut suites: Vec<(String, f64, usize)> = Vec::new();
    for ((name, &n), b) in names.iter().zip(sizes).zip(bits) {
        let suite = Path::new(name).parent().and_then(|p| p.file_name()).map_or(String::new(), |s| s.to_string_lossy().into_owned());
        if per_file {
            println!("{name}\t{n}\t{:.4}", b / n as f64);
        }
        match suites.iter_mut().find(|s| s.0 == suite) {
            Some(s) => {
                s.1 += b;
                s.2 += n;
            }
            None => suites.push((suite, *b, n)),
        }
    }
    let (tb, tn) = suites.iter().fold((0f64, 0usize), |a, s| (a.0 + s.1, a.1 + s.2));
    for (s, b, n) in &suites {
        eprintln!("  {s:<12} {n:>10} bytes  {:.4} bits/byte", b / *n as f64);
    }
    tb / tn.max(1) as f64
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
            let bo = BaseOpts {
                cfg,
                steps: get(&o, "steps", 3000),
                batch: get(&o, "batch", 512),
                lr: get(&o, "lr", 3e-3),
                seed: 42,
                eval_every: get(&o, "eval-every", 0),
            };
            // validation files are only measured, never trained on
            let mut vfiles = vec![];
            if let Some(v) = o.get("val") {
                read_tree(Path::new(v), &mut vfiles);
            }
            let vnames: Vec<(String, Vec<u8>)> = vfiles.clone();
            let val = make_docs(vfiles.into_iter().map(|(_, b)| b).collect());
            let docs = make_docs(docs);
            let base = train_base(&docs, &val, &bo);
            base.save(out).map_err(|e| e.to_string())?;
            eprintln!("saved {out} (fingerprint {:08x})", base.fingerprint());
            if !vnames.is_empty() {
                eprintln!("final validation:");
                let bpb = report(&base, vnames, false);
                eprintln!("  all          {bpb:.4} bits/byte");
            }
        }
        "export-feats" => {
            // lorapack export-feats <dir>... --out prefix : dump a corpus for the GPU trainer (tools/gpu_train.py)
            //   prefix.bytes (u8), prefix.feats (u16 LE x NP per byte, packed predictor outputs), prefix.docs (u64 LE start offsets, + total)
            use std::io::Write;
            let out = o.get("out").ok_or("--out required")?;
            let mut files = vec![];
            for p in &pos[1..] {
                read_tree(Path::new(p), &mut files);
            }
            let docs = make_docs(files.into_iter().map(|(_, b)| b).collect());
            let mut fb = std::io::BufWriter::new(std::fs::File::create(format!("{out}.bytes")).map_err(|e| e.to_string())?);
            let mut ff = std::io::BufWriter::new(std::fs::File::create(format!("{out}.feats")).map_err(|e| e.to_string())?);
            let mut starts: Vec<u8> = vec![];
            let mut off = 0u64;
            for d in &docs {
                starts.extend_from_slice(&off.to_le_bytes());
                off += d.bytes.len() as u64;
                fb.write_all(&d.bytes).map_err(|e| e.to_string())?;
                for f in &d.feats {
                    ff.write_all(&f.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
            starts.extend_from_slice(&off.to_le_bytes());
            std::fs::write(format!("{out}.docs"), starts).map_err(|e| e.to_string())?;
            eprintln!("exported {} docs, {} bytes, NP = {}", docs.len(), off, lorapack::pred::NP);
        }
        "eval" => {
            // lorapack eval <file|dir>... --base base.ncb   (ideal code length, base model only, per file)
            let bpath = o.get("base").ok_or("--base required")?;
            let mut files = vec![];
            for p in &pos[1..] {
                read_tree(Path::new(p), &mut files);
            }
            let bpb = if is_gru_file(bpath) {
                report_gru(&GruBase::load(bpath)?, files, true)
            } else if is_q8_file(bpath) {
                report_q8(&Q8::load(bpath)?, files, true)
            } else {
                report(&Base::load(bpath)?, files, true)
            };
            eprintln!("  all          {bpb:.4} bits/byte");
        }
        "compress" | "decompress" => {
            if pos.len() < 3 {
                return Err(USAGE.into());
            }
            let bpath = o.get("base").ok_or("--base required")?;
            let input = std::fs::read(&pos[1]).map_err(|e| format!("{}: {e}", pos[1]))?;
            let t0 = Instant::now();
            if is_gru_file(bpath) {
                let gb = GruBase::load(bpath)?;
                eprintln!("  (GRU base, {} hidden units; only output-layer adapters are searched)", gb.h);
                let out = if cmd == "compress" {
                    let eo = GruEncOpts {
                        ranks: list(&o, "ranks", "0,1,2"),
                        qbits: list(&o, "qbits", "4,5,6").into_iter().map(|v| v as u8).collect(),
                        epochs: get(&o, "epochs", 15),
                        batch: get(&o, "batch", 128),
                        lr: get(&o, "lr", 5e-3),
                        seed: get(&o, "seed", 0),
                        verbose: true,
                    };
                    let c = compress_gru(&gb, &input, &eo);
                    eprintln!("{} -> {} bytes ({:.3} bits/byte, ratio {:.2}x) in {:.1}s", input.len(), c.len(), c.len() as f64 * 8.0 / input.len().max(1) as f64, input.len() as f64 / c.len() as f64, t0.elapsed().as_secs_f32());
                    c
                } else {
                    let d = decompress_gru(&gb, &input)?;
                    let s = t0.elapsed().as_secs_f32();
                    eprintln!("{} -> {} bytes in {:.2}s ({:.0} KB/s)", input.len(), d.len(), s, d.len() as f32 / 1024.0 / s.max(1e-6));
                    d
                };
                std::fs::write(&pos[2], out).map_err(|e| e.to_string())?;
                return Ok(());
            }
            if is_q8_file(bpath) {
                let qm = Q8::load(bpath)?;
                let threads: usize = get(&o, "threads", 1);
                let out = if cmd == "compress" {
                    let c = compress_q8(&qm, &input, get(&o, "blocks", 1), threads);
                    eprintln!("{} -> {} bytes ({:.3} bits/byte, ratio {:.2}x) in {:.1}s ({:.1} KB/s)", input.len(), c.len(), c.len() as f64 * 8.0 / input.len().max(1) as f64, input.len() as f64 / c.len() as f64, t0.elapsed().as_secs_f32(), input.len() as f32 / 1024.0 / t0.elapsed().as_secs_f32().max(1e-6));
                    c
                } else {
                    let d = decompress_q8(&qm, &input, threads)?;
                    let sec = t0.elapsed().as_secs_f32();
                    eprintln!("{} -> {} bytes in {:.2}s ({:.1} KB/s)", input.len(), d.len(), sec, d.len() as f32 / 1024.0 / sec.max(1e-6));
                    d
                };
                std::fs::write(&pos[2], out).map_err(|e| e.to_string())?;
                return Ok(());
            }
            let base = Base::load(bpath)?;
            let out = if cmd == "compress" {
                let eo = EncOpts {
                    ranks: list(&o, "ranks", "0,2,4"),
                    masks: list(&o, "masks", "7").into_iter().map(|v| v as u8).collect(),
                    qbits: list(&o, "qbits", "4,6,8").into_iter().map(|v| v as u8).collect(),
                    epochs: get(&o, "epochs", 30),
                    batch: get(&o, "batch", 128),
                    lr: get(&o, "lr", 5e-3),
                    l1: get(&o, "l1", 0.0),
                    seed: get(&o, "seed", 0),
                    online: parse_online(o.get("online").map_or("", |s| s.as_str()))?,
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
