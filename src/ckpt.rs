//! Checkpoints inside one file: everything a coder or decoder carries from byte to byte is written out every few
//! minutes, so that hours of coding survive a shutdown. A resumed run produces the same bytes as an uninterrupted one.
//! The file is deleted when the run finishes. It is tied to the input, the model and the settings by a key; a
//! checkpoint with another key is ignored.

use std::path::PathBuf;
use std::time::{Duration, Instant};

/// State that can be written out and read back into a freshly made value of the same shape.
pub trait Snapshot {
    fn save(&self, out: &mut Vec<u8>);
    fn load(&mut self, r: &mut Reader);
}

pub struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
    /// set when the data ran out: the checkpoint is then not used
    pub bad: bool,
}

impl<'a> Reader<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Reader { b, pos: 0, bad: false }
    }
    pub fn take(&mut self, n: usize) -> &'a [u8] {
        match self.pos.checked_add(n).and_then(|end| self.b.get(self.pos..end)) {
            Some(s) => {
                self.pos += n;
                s
            }
            None => {
                self.bad = true;
                &[]
            }
        }
    }
    pub fn done(&self) -> bool {
        !self.bad && self.pos == self.b.len()
    }
}

macro_rules! number {
    ($($t:ty),*) => {$(
        impl Snapshot for $t {
            fn save(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn load(&mut self, r: &mut Reader) {
                let b = r.take(std::mem::size_of::<$t>());
                if !b.is_empty() {
                    *self = <$t>::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
    )*};
}
number!(u8, i8, u16, u32, i32, u64, i64, u128, f32, f64);

impl Snapshot for usize {
    fn save(&self, out: &mut Vec<u8>) {
        (*self as u64).save(out);
    }
    fn load(&mut self, r: &mut Reader) {
        let mut v = 0u64;
        v.load(r);
        *self = v as usize;
    }
}

/// A vector keeps the length it was made with, or grows to the stored one (the output written so far).
impl<T: Snapshot + Default + Clone> Snapshot for Vec<T> {
    fn save(&self, out: &mut Vec<u8>) {
        self.len().save(out);
        self.iter().for_each(|v| v.save(out));
    }
    fn load(&mut self, r: &mut Reader) {
        let mut n = 0usize;
        n.load(r);
        if n > r.b.len() {
            r.bad = true;
            return;
        }
        self.resize(n, T::default());
        self.iter_mut().for_each(|v| v.load(r));
    }
}

/// Where and how often a run writes its state.
pub struct Ckpt {
    path: PathBuf,
    every: Duration,
    last: Instant,
    key: u64,
    /// for tests: give up (keeping the checkpoint) once this many bytes have been coded
    pub stop_at: Option<usize>,
}

impl Ckpt {
    /// `what` names everything that must match for a resume (model, settings, direction); `data` is the input.
    pub fn new(path: PathBuf, every_seconds: u64, what: &str, data: &[u8]) -> Ckpt {
        let mut key = 0xcbf2_9ce4_8422_2325u64;
        for &b in what.as_bytes().iter().chain(data) {
            key = (key ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
        Ckpt { path, every: Duration::from_secs(every_seconds), last: Instant::now(), key, stop_at: None }
    }

    /// Restores `parts` and returns the number of bytes already coded, or 0 (leaving `parts` as made) without a usable
    /// checkpoint.
    pub fn resume(&self, parts: &mut [&mut dyn Snapshot]) -> usize {
        let Ok(b) = std::fs::read(&self.path) else { return 0 };
        let mut r = Reader::new(&b);
        let (mut key, mut t) = (0u64, 0usize);
        key.load(&mut r);
        t.load(&mut r);
        if r.bad || key != self.key {
            eprintln!("checkpoint {} belongs to another run; starting over", self.path.display());
            return 0;
        }
        parts.iter_mut().for_each(|p| p.load(&mut r));
        // a file cut short cannot happen: it is renamed into place only when complete
        assert!(r.done(), "damaged checkpoint {}: delete it", self.path.display());
        eprintln!("resumed at byte {t}");
        t
    }

    /// Call after `t` bytes are coded. Returns true if the run should stop (tests only).
    pub fn tick(&mut self, t: usize, parts: &[&dyn Snapshot]) -> bool {
        let stop = self.stop_at == Some(t);
        if stop || (t % 1024 == 0 && self.last.elapsed() >= self.every) {
            let mut out = Vec::new();
            self.key.save(&mut out);
            t.save(&mut out);
            parts.iter().for_each(|p| p.save(&mut out));
            let tmp = self.path.with_extension("tmp");
            // without a checkpoint only the time since the last one is at risk
            if std::fs::write(&tmp, &out).and_then(|_| std::fs::rename(&tmp, &self.path)).is_err() {
                eprintln!("warning: could not write {}", self.path.display());
            }
            self.last = Instant::now();
        }
        stop
    }

    pub fn finish(&self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
