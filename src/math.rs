//! Deterministic f32 kernels. Every reduction has a fixed association order so
//! results are bit-identical on any x86-64 CPU (SSE2 or AVX2 path alike).

/// AVX2 path available? `LORAPACK_NO_AVX2=1` forces the portable path (used to test that both paths agree bit for bit).
#[cfg(target_arch = "x86_64")]
fn use_avx2() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::env::var_os("LORAPACK_NO_AVX2").is_none())
}

#[inline(always)]
fn dot_impl(a: &[f32], b: &[f32]) -> f32 {
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    let mut acc = [0f32; 8];
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

#[inline(always)]
fn matvec_acc_impl(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    for (o, row) in out.iter_mut().zip(w.chunks_exact(cols)) {
        *o += dot_impl(row, x);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_acc_avx2(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    matvec_acc_impl(w, cols, x, out)
}

/// out[o] += dot(W[o, :], x). W is row-major [out.len()][cols].
pub fn matvec_acc(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), cols * out.len());
    debug_assert_eq!(x.len(), cols);
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2() {
            unsafe { return matvec_acc_avx2(w, cols, x, out) }
        }
    }
    matvec_acc_impl(w, cols, x, out)
}

/// dx[j] += sum_o W[o][j] * dy[o]
pub fn matvec_t_acc(w: &[f32], cols: usize, dy: &[f32], dx: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2() {
            unsafe { return matvec_t_acc_avx2(w, cols, dy, dx) }
        }
    }
    matvec_t_acc_impl(w, cols, dy, dx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_t_acc_avx2(w: &[f32], cols: usize, dy: &[f32], dx: &mut [f32]) {
    matvec_t_acc_impl(w, cols, dy, dx)
}

// element-wise, so the AVX2 path rounds exactly as the portable one (no fused multiply-add is enabled)
#[inline(always)]
fn matvec_t_acc_impl(w: &[f32], cols: usize, dy: &[f32], dx: &mut [f32]) {
    for (&d, row) in dy.iter().zip(w.chunks_exact(cols)) {
        if d != 0.0 {
            for (a, &b) in dx.iter_mut().zip(row) {
                *a += d * b;
            }
        }
    }
}

/// g[o][j] += dy[o] * x[j]
pub fn outer_acc(g: &mut [f32], cols: usize, dy: &[f32], x: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2() {
            unsafe { return outer_acc_avx2(g, cols, dy, x) }
        }
    }
    outer_acc_impl(g, cols, dy, x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn outer_acc_avx2(g: &mut [f32], cols: usize, dy: &[f32], x: &[f32]) {
    outer_acc_impl(g, cols, dy, x)
}

#[inline(always)]
fn outer_acc_impl(g: &mut [f32], cols: usize, dy: &[f32], x: &[f32]) {
    for (&d, row) in dy.iter().zip(g.chunks_exact_mut(cols)) {
        if d != 0.0 {
            for (a, &b) in row.iter_mut().zip(x) {
                *a += d * b;
            }
        }
    }
}

/// exp built only from + * floor and bit ops: identical on every machine
/// (libm exp is not guaranteed to be). Relative error ~1e-5.
#[inline]
pub fn exp_f(x: f32) -> f32 {
    let x = x.max(-87.0).min(88.0);
    let t = x * 1.442_695_04_f32;
    let n = t.floor();
    let f = t - n;
    let p = 1.0
        + f * (0.693_147_2
            + f * (0.240_226_5
                + f * (0.055_504_11 + f * (0.009_618_13 + f * (0.001_333_36 + f * 0.000_154_035)))));
    f32::from_bits(((n as i32 + 127) as u32) << 23) * p
}

/// Natural logarithm of a positive, normal f32, from + * / and bit operations only (see `exp_f`). Absolute error
/// below 1e-6.
#[inline]
pub fn ln_f(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) as i32 - 127) as f32;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000); // in [1, 2)
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    e * 0.693_147_2 + 2.0 * t * (1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 / 11.0)))))
}

/// In-place softmax with the deterministic exp.
pub fn softmax(l: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &v in l.iter() {
        m = m.max(v);
    }
    let mut s = 0.0f32;
    for v in l.iter_mut() {
        *v = exp_f(*v - m);
        s += *v;
    }
    let inv = 1.0 / s;
    for v in l.iter_mut() {
        *v *= inv;
    }
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// uniform in [-1, 1)
    pub fn uni(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[inline(always)]
fn sparse_acc_impl(wt: &[f32], n_out: usize, x: &[f32], out: &mut [f32]) {
    for (&v, row) in x.iter().zip(wt.chunks_exact(n_out)) {
        if v != 0.0 {
            for (o, &w) in out.iter_mut().zip(row) {
                *o += v * w;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sparse_acc_avx2(wt: &[f32], n_out: usize, x: &[f32], out: &mut [f32]) {
    sparse_acc_impl(wt, n_out, x, out)
}

/// out[o] += sum_j x[j] * Wt[j][o], skipping zero x[j] (post-ReLU activations are
/// ~half zeros). Wt is the transposed weight matrix, row-major [x.len()][n_out].
/// Accumulation order per output is fixed (ascending j) => deterministic.
pub fn sparse_acc(wt: &[f32], n_out: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(wt.len(), x.len() * n_out);
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2() {
            unsafe { return sparse_acc_avx2(wt, n_out, x, out) }
        }
    }
    sparse_acc_impl(wt, n_out, x, out)
}
