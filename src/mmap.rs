//! A model file mapped into memory, and int8 weight arrays that point into it.
//!
//! The point is speed, not memory: a recurrent model's weights are a few megabytes, read in full for every byte coded.
//! Processes that each keep a private copy push each other out of the processor's shared cache and are limited by main
//! memory; processes that map the same file share the same pages, and so the same cache lines.
//!
//! The file must not be changed while it is mapped. Where mapping is not available the file is read instead.

use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

/// The contents of a file.
pub enum Bytes {
    Mapped { at: *const u8, len: usize },
    Owned(Vec<u8>),
}

// SAFETY: the mapping is read-only and lives as long as the value
unsafe impl Send for Bytes {}
unsafe impl Sync for Bytes {}

impl Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            // SAFETY: `at` is the start of a live mapping of `len` bytes
            Bytes::Mapped { at, len } => unsafe { std::slice::from_raw_parts(*at, *len) },
            Bytes::Owned(v) => v,
        }
    }
}

impl Bytes {
    pub fn open(path: &str) -> std::io::Result<Bytes> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len() as usize;
        match (len > 0).then(|| sys::map(&file, len)).flatten() {
            Some(at) => Ok(Bytes::Mapped { at, len }),
            None => std::fs::read(path).map(Bytes::Owned),
        }
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        if let Bytes::Mapped { at, len } = self {
            sys::unmap(*at, *len);
        }
    }
}

/// A run of int8 weights inside a `Bytes`.
pub struct Weights {
    of: Arc<Bytes>,
    at: usize,
    len: usize,
}

impl Weights {
    pub fn new(of: &Arc<Bytes>, at: usize, len: usize) -> Weights {
        assert!(at.checked_add(len).is_some_and(|end| end <= of.len()), "weights outside the model file");
        Weights { of: of.clone(), at, len }
    }
}

impl From<Vec<i8>> for Weights {
    fn from(v: Vec<i8>) -> Weights {
        let len = v.len();
        Weights { of: Arc::new(Bytes::Owned(v.into_iter().map(|x| x as u8).collect())), at: 0, len }
    }
}

impl Deref for Weights {
    type Target = [i8];
    fn deref(&self) -> &[i8] {
        let bytes = &self.of[self.at..self.at + self.len];
        // SAFETY: i8 and u8 have the same size, alignment and valid values
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) }
    }
}

/// f32 weights: private, or a view into a file that several processes map.
pub enum Floats {
    Owned(Vec<f32>),
    Shared { of: Arc<Bytes>, at: usize, len: usize },
}

impl Default for Floats {
    fn default() -> Floats {
        Floats::Owned(Vec::new())
    }
}

impl From<Vec<f32>> for Floats {
    fn from(v: Vec<f32>) -> Floats {
        Floats::Owned(v)
    }
}

impl Deref for Floats {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Floats::Owned(v) => v,
            // SAFETY: `share` only makes views that lie inside the file and are a multiple of 4 bytes from its start,
            // which is aligned to a page; every bit pattern is an f32
            Floats::Shared { of, at, len } => unsafe { std::slice::from_raw_parts(of.as_ptr().add(*at).cast(), *len) },
        }
    }
}

/// Replaces computed weights by views into the file `dir/name`, so that processes with the same weights share them.
/// The file is written if it is not there, and used only if it holds exactly these weights; otherwise, and if
/// anything fails, the private copies stay.
pub fn share(dir: &Path, name: &str, arrays: &mut [&mut Floats]) {
    let want: Vec<u8> = arrays.iter().flat_map(|a| a.iter().flat_map(|x| x.to_ne_bytes())).collect();
    let path = dir.join(name);
    if !path.exists() {
        // written under another name first: no process ever sees half a file
        let tmp = dir.join(format!("{name}.{}", std::process::id()));
        if std::fs::write(&tmp, &want).is_ok() && std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
    let Some(Ok(got)) = path.to_str().map(Bytes::open) else { return };
    if !matches!(got, Bytes::Mapped { .. }) || got[..] != want[..] {
        return;
    }
    let got = Arc::new(got);
    let mut at = 0;
    for a in arrays {
        let len = a.len();
        **a = Floats::Shared { of: got.clone(), at, len };
        at += 4 * len;
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::ptr::{null, null_mut};

    const PAGE_READONLY: u32 = 2;
    const FILE_MAP_READ: u32 = 4;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(file: *mut c_void, security: *mut c_void, protect: u32, size_high: u32, size_low: u32, name: *const u16) -> *mut c_void;
        fn MapViewOfFile(mapping: *mut c_void, access: u32, offset_high: u32, offset_low: u32, bytes: usize) -> *mut c_void;
        fn UnmapViewOfFile(base: *const c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub fn map(file: &std::fs::File, len: usize) -> Option<*const u8> {
        // SAFETY: the handle is an open file; the view keeps the mapping object alive after its handle is closed
        unsafe {
            let mapping = CreateFileMappingW(file.as_raw_handle().cast(), null_mut(), PAGE_READONLY, 0, 0, null());
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
            CloseHandle(mapping);
            (!at.is_null()).then_some(at as *const u8)
        }
    }

    pub fn unmap(at: *const u8, _len: usize) {
        // SAFETY: `at` came from MapViewOfFile and is unmapped once
        unsafe { UnmapViewOfFile(at.cast()) };
    }
}

#[cfg(all(unix, target_pointer_width = "64"))]
mod sys {
    use std::ffi::c_void;
    use std::os::fd::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_SHARED: i32 = 1;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    pub fn map(file: &std::fs::File, len: usize) -> Option<*const u8> {
        // SAFETY: a new read-only mapping of an open file, at an address chosen by the system
        let at = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0) };
        (at as isize != -1).then_some(at as *const u8)
    }

    pub fn unmap(at: *const u8, len: usize) {
        // SAFETY: `at` and `len` are those of a mapping made above, unmapped once
        unsafe { munmap(at as *mut c_void, len) };
    }
}

#[cfg(not(any(windows, all(unix, target_pointer_width = "64"))))]
mod sys {
    pub fn map(_file: &std::fs::File, _len: usize) -> Option<*const u8> {
        None
    }
    pub fn unmap(_at: *const u8, _len: usize) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mapped_file_reads_like_the_file() {
        let path = std::env::temp_dir().join(format!("lorapack-mmap-{}", std::process::id()));
        let data: Vec<u8> = (0..10_000u32).map(|i| (i * 7) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let bytes = Arc::new(Bytes::open(path.to_str().unwrap()).unwrap());
        assert_eq!(&bytes[..], &data[..]);
        let w = Weights::new(&bytes, 5, 100);
        drop(bytes); // the weights keep the file mapped
        assert!(w.iter().zip(&data[5..105]).all(|(&a, &b)| a as u8 == b));
        drop(w);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn shared_floats_keep_their_values() {
        let dir = std::env::temp_dir();
        let name = format!("lorapack-floats-{}", std::process::id());
        let values: (Vec<f32>, Vec<f32>) = ((0..1000).map(|i| i as f32 / 7.0).collect(), vec![-1.5; 33]);
        for _ in 0..2 {
            // the second time round the file is already there
            let (mut a, mut b) = (Floats::from(values.0.clone()), Floats::from(values.1.clone()));
            share(&dir, &name, &mut [&mut a, &mut b]);
            assert!(matches!(a, Floats::Shared { .. }));
            assert_eq!((&a[..], &b[..]), (&values.0[..], &values.1[..]));
        }
        // a file with other contents is not used
        let mut c = Floats::from(vec![2.0f32; 1033]);
        share(&dir, &name, &mut [&mut c]);
        assert!(matches!(c, Floats::Owned(_)) && c[..] == [2.0; 1033]);
        std::fs::remove_file(dir.join(&name)).unwrap();
    }
}
