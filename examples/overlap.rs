//! Contamination check: what fraction of each evaluation file's 32-byte windows occur anywhere in a reference set?
//!
//!   cargo run --release --example overlap -- <reference-dir> <eval-dir>...
//!
//!   cargo run --release --example overlap -- --drop 20 <shard-dir> <eval-dir>...
//!
//! With --drop the shards are rewritten without the documents of which more than that percentage of windows occur in an
//! evaluation file, and without every stretch of 256 bytes or more that occurs in one (windows that are nearly one
//! repeated byte, such as runs of zeros or spaces, are not counted).
//!
//! Predictor features (`*.feats`, `*.tmp`) and document indexes (`*.docs`) inside a shard directory are not data and are skipped.
//! Prints one line per eval file: path, number of windows, percentage of windows also present in the reference
//! data (exact 32-byte matches, 64-bit rolling hash), and percentage of the bytes in matching stretches of 256
//! bytes or more; the first percentage is repeated per suite (parent directory) at the end.

use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const W: usize = 32;
const MIN_CUT: usize = 256;
const B: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Default)]
struct Id(u64);
impl Hasher for Id {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}
type Set = HashSet<u64, BuildHasherDefault<Id>>;

fn files(p: &Path, out: &mut Vec<std::path::PathBuf>) {
    if p.is_dir() {
        let mut es: Vec<_> = std::fs::read_dir(p).unwrap().flatten().map(|e| e.path()).collect();
        es.sort();
        for e in es {
            files(&e, out);
        }
    } else {
        out.push(p.to_path_buf());
    }
}

/// Rewrites the training shards without documents that largely occur in the evaluation files.
fn drop_docs(limit: f64, shards: &Path, evals: &[std::path::PathBuf]) {
    let mut want = Set::default();
    for p in evals {
        windows(&std::fs::read(p).unwrap(), |h| {
            want.insert(h);
        });
    }
    let mut paths = vec![];
    files(shards, &mut paths);
    // shards with features were filtered before the features were computed
    paths.retain(|p| p.extension().is_some_and(|x| x == "bytes") && !p.with_extension("feats").exists());
    let next = AtomicUsize::new(0);
    let (docs, dropped, bytes) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let (cuts, cut_bytes) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..6 {
            sc.spawn(|| {
                while let Some(p) = paths.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let data = std::fs::read(p).unwrap();
                    let index = std::fs::read(p.with_extension("docs")).unwrap();
                    let starts: Vec<usize> = index.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as usize).collect();
                    assert_eq!(starts.last(), Some(&data.len()), "{}: document index does not match", p.display());
                    let (mut kept, mut new_starts) = (Vec::with_capacity(data.len()), vec![0u64]);
                    for w in starts.windows(2) {
                        let d = &data[w[0]..w[1]];
                        // changes[i]: number of positions up to i that differ from their predecessor
                        let mut changes = vec![0u32; d.len()];
                        for i in 1..d.len() {
                            changes[i] = changes[i - 1] + (d[i] != d[i - 1]) as u32;
                        }
                        let (mut n, mut m, mut i) = (0usize, 0usize, 0usize);
                        // copied stretches: maximal runs of consecutive matching windows
                        let (mut run, mut stretches) = (0usize, Vec::new());
                        let mut close = |run: usize, end: usize| {
                            if run > 0 && run + W - 1 >= MIN_CUT {
                                stretches.push((end - run, end + W - 1));
                            }
                        };
                        windows(d, |h| {
                            let mut hit = false;
                            if changes[i + W - 1] - changes[i] >= 4 {
                                n += 1;
                                hit = want.contains(&h);
                                m += hit as usize;
                            }
                            if hit {
                                run += 1;
                            } else {
                                close(run, i);
                                run = 0;
                            }
                            i += 1;
                        });
                        close(run, i);
                        docs.fetch_add(1, Ordering::Relaxed);
                        if m as f64 > limit / 100.0 * n as f64 {
                            dropped.fetch_add(1, Ordering::Relaxed);
                            bytes.fetch_add(d.len(), Ordering::Relaxed);
                            continue;
                        }
                        let mut from = 0;
                        let before = kept.len();
                        for &(a, b) in &stretches {
                            if a > from {
                                kept.extend_from_slice(&d[from..a]);
                            }
                            from = from.max(b);
                        }
                        kept.extend_from_slice(&d[from..]);
                        if !stretches.is_empty() {
                            cuts.fetch_add(stretches.len(), Ordering::Relaxed);
                            cut_bytes.fetch_add(d.len() - (kept.len() - before), Ordering::Relaxed);
                        }
                        if kept.len() > before {
                            new_starts.push(kept.len() as u64);
                        }
                    }
                    if kept.len() < data.len() {
                        let _ = std::fs::remove_file(p.with_extension("feats")); // stale after a rewrite
                        // both files are complete before either replaces the old one
                        std::fs::write(p.with_extension("bytes.tmp"), &kept).unwrap();
                        std::fs::write(p.with_extension("docs.tmp"), new_starts.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                        std::fs::rename(p.with_extension("bytes.tmp"), p).unwrap();
                        std::fs::rename(p.with_extension("docs.tmp"), p.with_extension("docs")).unwrap();
                    }
                }
            });
        }
    });
    println!("dropped {} of {} documents ({} bytes) with more than {limit}% of their windows in the evaluation files",
             dropped.into_inner(), docs.into_inner(), bytes.into_inner());
    println!("cut {} copied stretches of at least {MIN_CUT} bytes ({} bytes)", cuts.into_inner(), cut_bytes.into_inner());
}

/// Calls `f` with the hash of every W-byte window of `b`.
fn windows(b: &[u8], mut f: impl FnMut(u64)) {
    if b.len() < W {
        return;
    }
    let bw = (0..W).fold(1u64, |a, _| a.wrapping_mul(B)); // B^W
    let mut h = 0u64;
    for (i, &c) in b.iter().enumerate() {
        h = h.wrapping_mul(B).wrapping_add(c as u64 + 1);
        if i >= W {
            h = h.wrapping_sub((b[i - W] as u64 + 1).wrapping_mul(bw));
        }
        if i + 1 >= W {
            f(h);
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "--drop" {
        let mut evals = vec![];
        for d in &a[4..] {
            files(Path::new(d), &mut evals);
        }
        return drop_docs(a[2].parse().unwrap(), Path::new(&a[3]), &evals);
    }
    let (mut refs, mut evals) = (vec![], vec![]);
    files(Path::new(&a[1]), &mut refs);
    refs.retain(|p| !p.extension().is_some_and(|x| x == "feats" || x == "docs" || x == "tmp"));
    for d in &a[2..] {
        files(Path::new(d), &mut evals);
    }
    let data: Vec<Vec<u8>> = evals.iter().map(|p| std::fs::read(p).unwrap()).collect();
    let mut want = Set::default();
    for d in &data {
        windows(d, |h| {
            want.insert(h);
        });
    }
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let mut hit = Set::default();
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let mut found = Set::default();
                    while let Some(p) = refs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        windows(&std::fs::read(p).unwrap(), |h| {
                            if want.contains(&h) {
                                found.insert(h);
                            }
                        });
                    }
                    found
                })
            })
            .collect();
        for h in hs {
            hit.extend(h.join().unwrap());
        }
    });
    let mut suites: Vec<(String, usize, usize)> = vec![];
    for (p, d) in evals.iter().zip(&data) {
        let (mut n, mut m) = (0usize, 0usize);
        // bytes in runs of matching windows that span at least MIN_CUT bytes (near-constant windows do not count, as
        // in --drop); the windows of a run may come from different places in the reference data
        let (mut long, mut run, mut changes, mut i) = (0usize, 0usize, 0usize, 0usize);
        for j in 1..W.min(d.len()) {
            changes += (d[j] != d[j - 1]) as usize;
        }
        let mut close = |run: usize| {
            if run > 0 && run + W - 1 >= MIN_CUT {
                long += run + W - 1;
            }
        };
        windows(d, |h| {
            let found = hit.contains(&h);
            n += 1;
            m += found as usize;
            if found && changes >= 4 {
                run += 1;
            } else {
                close(run);
                run = 0;
            }
            if i + W < d.len() {
                changes += (d[i + W] != d[i + W - 1]) as usize;
                changes -= (d[i + 1] != d[i]) as usize;
            }
            i += 1;
        });
        close(run);
        println!("{}\t{}\t{:.2}%\t{:.2}%", p.display(), n, 100.0 * m as f64 / n.max(1) as f64, 100.0 * long as f64 / d.len().max(1) as f64);
        let s = p.parent().and_then(|x| x.file_name()).unwrap().to_string_lossy().into_owned();
        match suites.iter_mut().find(|x| x.0 == s) {
            Some(x) => {
                x.1 += n;
                x.2 += m;
            }
            None => suites.push((s, n, m)),
        }
    }
    for (s, n, m) in suites {
        println!("SUITE\t{s}\t{n}\t{:.2}%", 100.0 * m as f64 / n.max(1) as f64);
    }
}
