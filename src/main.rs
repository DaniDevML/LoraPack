use lorapack::ckpt::Ckpt;
use lorapack::codec::*;
use lorapack::gru::*;
use lorapack::q8::*;
use lorapack::rec::{is_rec_file, Rec};
use lorapack::model::*;
use lorapack::net::Net;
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
      --hybrid rank:mask:lr:every,... adds candidates that send an adapter and keep adapting it while coding
      --mixed rank:mask:lr:every,... adds online candidates mixed with a context model of the file (helps long files)
      --rate W adds the cost of sending the adapter to its fit (0 = off), --hybrid-fit lr:rate fits the hybrid's adapters separately; --qat B makes the fit aware of B-bit quantization
  lorapack study      <file> --base base.ncb [options of compress]
      one TSV line: size of the best candidate of each kind (base, sent, online, hybrid), each decoded and compared
      --cache dir keeps finished fits and candidates, so that an interrupted run resumes
  compress and decompress of a long file take --checkpoint <file> [--checkpoint-every seconds, 600]: the run writes its
      state there and resumes from it (compress: with --ranks 0, or --ranks \"\" and one --online or --mixed setting)
  lorapack decompress <in> <out> --base base.ncb
  the --base file selects the model family (detected from its header):
      MLP (NCB1, default)  the shared base of the paper, all of the above
      GRU (NCG1)           recurrent base; compress searches output-layer adapters only (--ranks 0,1,2 --qbits 4,5,6 --epochs 15 --seed)
      int8 (NCQ1)          integer-only base, no adapters; compress --blocks N --threads N (independent blocks coded in parallel)
      recurrent (NCR1)     integer-only recurrent base (tools/train_rec.py); int8 options, or with --ranks/--online/--hybrid
                           the adapter modes of the MLP on its last channel mix and output layer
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

fn report_int<M: IntModel>(base: &M, files: Vec<(String, Vec<u8>)>, per_file: bool) -> f64 {
    let names: Vec<String> = files.iter().map(|(p, _)| p.clone()).collect();
    let sizes: Vec<usize> = files.iter().map(|(_, b)| b.len()).collect();
    let data: Vec<&[u8]> = files.iter().map(|(_, b)| b.as_slice()).collect();
    let bits = evaluate_q8(base, &data);
    summarize(&names, &sizes, &bits, per_file)
}

/// compress / decompress with an integer-only base model.
fn code_int<M: IntModel>(m: &M, cmd: &str, input: &[u8], out_path: &str, o: &HashMap<String, String>) -> Result<(), String> {
    let t0 = Instant::now();
    let threads: usize = get(o, "threads", 1);
    let out = if cmd == "compress" {
        let c = compress_q8(m, input, get(o, "blocks", 1), threads);
        eprintln!("{} -> {} bytes ({:.3} bits/byte, ratio {:.2}x) in {:.1}s ({:.1} KB/s)", input.len(), c.len(), c.len() as f64 * 8.0 / input.len().max(1) as f64, input.len() as f64 / c.len() as f64, t0.elapsed().as_secs_f32(), input.len() as f32 / 1024.0 / t0.elapsed().as_secs_f32().max(1e-6));
        c
    } else {
        let d = decompress_q8(m, input, threads)?;
        let sec = t0.elapsed().as_secs_f32();
        eprintln!("{} -> {} bytes in {:.2}s ({:.1} KB/s)", input.len(), d.len(), sec, d.len() as f32 / 1024.0 / sec.max(1e-6));
        d
    };
    std::fs::write(out_path, out).map_err(|e| e.to_string())
}

/// The adapter and online options shared by `compress` and `study`.
fn enc_opts(o: &HashMap<String, String>, defaults: (&str, &str, usize), verbose: bool) -> Result<EncOpts, String> {
    let (ranks, qbits, epochs) = defaults;
    Ok(EncOpts {
        ranks: list(o, "ranks", ranks),
        masks: list(o, "masks", "7").into_iter().map(|v| v as u8).collect(),
        qbits: list(o, "qbits", qbits).into_iter().map(|v| v as u8).collect(),
        epochs: get(o, "epochs", epochs),
        batch: get(o, "batch", 128),
        lr: get(o, "lr", 5e-3),
        l1: get(o, "l1", 0.0),
        seed: get(o, "seed", 0),
        online: parse_online(o.get("online").map_or("", |s| s.as_str()))?,
        hybrid: parse_online(o.get("hybrid").map_or("", |s| s.as_str()))?,
        rate: get(o, "rate", 0.0),
        hybrid_fit: match o.get("hybrid-fit") {
            None => None,
            Some(v) => Some(v.split_once(':').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                .ok_or_else(|| format!("--hybrid-fit expects lr:rate, got '{v}'"))?),
        },
        qat: get(o, "qat", 0),
        verbose,
        mixed: parse_online(o.get("mixed").map_or("", |s| s.as_str()))?,
        cache: o.get("cache").map(std::path::PathBuf::from),
    })
}

/// compress / decompress with per-file adaptation.
fn code_adapted<N: Net>(net: &N, cmd: &str, input: &[u8], out_path: &str, o: &HashMap<String, String>) -> Result<(), String> {
    let t0 = Instant::now();
    // --checkpoint <file>: a single long run (the base model alone or one online setting) that can be interrupted
    let mut ck = o.get("checkpoint").map(|p| {
        let what = format!("{cmd} {:08x} {:?} {:?}", net.fingerprint(), o.get("ranks"), (o.get("online"), o.get("mixed")));
        Ckpt::new(p.into(), get(o, "checkpoint-every", 600), &what, input)
    });
    let out = if let (Some(ck), "compress") = (ck.as_mut(), cmd) {
        let eo = enc_opts(o, ("0", "4,6,8", 30), false)?;
        let how = match (eo.ranks.as_slice(), eo.online.as_slice(), eo.mixed.as_slice(), eo.hybrid.as_slice()) {
            ([0], [], [], []) => Adapt::None,
            ([], [c], [], []) => Adapt::Online(*c),
            ([], [], [c], []) => Adapt::Mixed(*c, lorapack::mix::FILE_ORDER),
            _ => return Err("--checkpoint takes --ranks 0, or --ranks \"\" with one --online or --mixed setting".into()),
        };
        let c = one_arm_ck(net, input, how, ck).expect("nothing stops the run");
        eprintln!("{} -> {} bytes in {:.1}s", input.len(), c.len(), t0.elapsed().as_secs_f32());
        c
    } else if cmd == "compress" {
        let c = compress(net, input, &enc_opts(o, ("0,2,4", "4,6,8", 30), true)?);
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
        let d = decompress_ck(net, input, ck.as_mut())?.expect("nothing stops the run");
        let s = t0.elapsed().as_secs_f32();
        eprintln!("{} -> {} bytes in {:.2}s ({:.0} KB/s)", input.len(), d.len(), s, d.len() as f32 / 1024.0 / s.max(1e-6));
        d
    };
    std::fs::write(out_path, out).map_err(|e| e.to_string())?;
    if let Some(ck) = ck {
        ck.finish();
    }
    Ok(())
}

/// One TSV line: the size of the best candidate of each kind, each decoded and compared.
fn study<N: Net>(net: &N, file: &str, data: &[u8], o: &HashMap<String, String>) -> Result<(), String> {
    let eo = enc_opts(o, ("0,1,2", "4,5,6", 8), false)?;
    let t0 = Instant::now();
    let all = candidates(net, data, &eo);
    let search = t0.elapsed().as_secs_f64();
    // the first online configuration is also reported by itself (the one fixed in advance)
    let fixed = all.iter().find(|c| c.arm == Arm::Online);
    let best = |arm| all.iter().filter(move |c| c.arm == arm).min_by_key(|c| c.bytes.len());
    // the base model's file is stored raw when that is smaller; it is still its candidate
    let columns = [best(Arm::Base), best(Arm::Sent), fixed, best(Arm::Online), best(Arm::Hybrid)];
    let mut row = format!("{file}\t{}", data.len());
    let mut ok = true;
    for c in &columns {
        match c {
            Some(c) => {
                ok &= decompress(net, &c.bytes).is_ok_and(|d| d == data);
                row += &format!("\t{}\t{}", c.bytes.len(), c.what.split(':').next().unwrap_or(""));
            }
            None => row += "\t\t",
        }
    }
    println!("{row}\t{}\t{search:.1}\t{:.1}", if ok { "ok" } else { "FAIL" }, t0.elapsed().as_secs_f64());
    Ok(())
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
        "feats" => {
            // lorapack feats <shard-dir> [--first n] : predictor features of the training shards of bench/prepare_data_v2.py
            //   <name>.bytes + <name>.docs -> <name>.feats (u16 LE x NP per byte). Finished shards are skipped, so it can be restarted.
            let dir = pos.get(1).ok_or("shard directory required")?;
            let mut shards: Vec<_> = std::fs::read_dir(dir)
                .map_err(|e| e.to_string())?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "bytes"))
                .collect();
            shards.sort();
            let first: usize = get(&o, "first", shards.len());
            let t0 = Instant::now();
            for path in shards.iter().take(first) {
                let out = path.with_extension("feats");
                let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
                if std::fs::metadata(&out).is_ok_and(|m| m.len() as usize == bytes.len() * lorapack::pred::NP * 2) {
                    continue;
                }
                let starts: Vec<usize> = std::fs::read(path.with_extension("docs"))
                    .map_err(|e| e.to_string())?
                    .chunks_exact(8)
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap()) as usize)
                    .collect();
                if starts.last() != Some(&bytes.len()) {
                    return Err(format!("{}: document index does not match", path.display()));
                }
                let next = std::sync::atomic::AtomicUsize::new(0);
                let mut parts: Vec<(usize, Vec<u16>)> = std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..num_threads())
                        .map(|_| {
                            sc.spawn(|| {
                                let mut done = vec![];
                                loop {
                                    let d = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if d + 1 >= starts.len() {
                                        return done;
                                    }
                                    done.push((d, lorapack::pred::precompute(&bytes[starts[d]..starts[d + 1]])));
                                }
                            })
                        })
                        .collect();
                    hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
                });
                parts.sort_unstable_by_key(|p| p.0);
                let mut raw = Vec::with_capacity(bytes.len() * lorapack::pred::NP * 2);
                for (_, f) in &parts {
                    raw.extend(f.iter().flat_map(|v| v.to_le_bytes()));
                }
                let tmp = path.with_extension("feats.tmp");
                std::fs::write(&tmp, &raw).map_err(|e| e.to_string())?;
                std::fs::rename(&tmp, &out).map_err(|e| e.to_string())?;
                eprintln!("{} done ({} docs, {} bytes, {:.0} s elapsed)", out.display(), parts.len(), bytes.len(), t0.elapsed().as_secs_f64());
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
                report_int(&Q8::load(bpath)?, files, true)
            } else if is_rec_file(bpath) {
                report_int(&Rec::load(bpath)?, files, true)
            } else {
                report(&Base::load(bpath)?, files, true)
            };
            eprintln!("  all          {bpb:.4} bits/byte");
        }
        "study" => {
            let bpath = o.get("base").ok_or("--base required")?;
            let file = pos.get(1).ok_or(USAGE)?;
            let data = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
            if is_rec_file(bpath) {
                study(&Rec::load(bpath)?, file, &data, &o)?;
            } else {
                study(&Base::load(bpath)?, file, &data, &o)?;
            }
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
                return code_int(&Q8::load(bpath)?, cmd, &input, &pos[2], &o);
            }
            if is_rec_file(bpath) {
                let m = Rec::load(bpath)?;
                // the adapter modes (2-4) when asked for or found in the file; otherwise the integer coder
                let adapt = if cmd == "compress" {
                    ["ranks", "online", "hybrid", "mixed", "checkpoint"].iter().any(|k| o.contains_key(*k))
                } else {
                    matches!(input.get(3), Some(2..=4 | 7)) || o.contains_key("checkpoint")
                };
                if !adapt {
                    return code_int(&m, cmd, &input, &pos[2], &o);
                }
                return code_adapted(&m, cmd, &input, &pos[2], &o);
            }
            return code_adapted(&Base::load(bpath)?, cmd, &input, &pos[2], &o);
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
