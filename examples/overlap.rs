//! Contamination check: what fraction of each evaluation file's 32-byte windows occur anywhere in a reference set?
//!
//!   cargo run --release --example overlap -- <reference-dir> <eval-dir>
//!
//! Prints one line per eval file: path, number of windows, percentage of windows also present in the reference
//! data (exact 32-byte matches, 64-bit rolling hash), and the same per suite (parent directory) at the end.

use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

const W: usize = 32;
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
    let (mut refs, mut evals) = (vec![], vec![]);
    files(Path::new(&a[1]), &mut refs);
    files(Path::new(&a[2]), &mut evals);
    let data: Vec<Vec<u8>> = evals.iter().map(|p| std::fs::read(p).unwrap()).collect();
    let mut want = Set::default();
    for d in &data {
        windows(d, |h| {
            want.insert(h);
        });
    }
    let mut hit = Set::default();
    for p in &refs {
        windows(&std::fs::read(p).unwrap(), |h| {
            if want.contains(&h) {
                hit.insert(h);
            }
        });
    }
    let mut suites: Vec<(String, usize, usize)> = vec![];
    for (p, d) in evals.iter().zip(&data) {
        let (mut n, mut m) = (0usize, 0usize);
        windows(d, |h| {
            n += 1;
            m += hit.contains(&h) as usize;
        });
        println!("{}\t{}\t{:.2}%", p.display(), n, 100.0 * m as f64 / n.max(1) as f64);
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
