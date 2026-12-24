#!/usr/bin/env python3
"""Quantization-aware GPU trainer for the recurrent base model ("pick 2"): a stack of gated linear recurrent layers.

Network (executed with integers only by src/rec.rs):
    x   = the 38 slot embeddings of the MLP base (12 context bytes, 13 predictor bytes, 13 confidence buckets), 16-d each
    s   = W_in x + b_in                                          (the residual stream, D = 256 wide)
    6 x { time mix:     a = sat(s)                               (s clipped to +-4, 8 bits)
                        z = sigmoid(Wz [a_t, a_t-1] + bz),  c = clip(Wc [a_t, a_t-1] + bc, -1, 1)
                        h_t = h_t-1 + z (c - h_t-1)              (per channel: linear in h, so a whole window is two large products and a scan)
                        s += W_o q(h_t) + b_o
          channel mix:  f = clip(W_1 sat(s) + b_1, 0, 6);  s += W_2 f + b_2 }
    logits = W_out sat(s) + b_out + predictor biases
All weights are int8 with one scale per output row (embeddings: one shared scale) and are fake-quantized in the forward pass, as are the
activations; gradients pass straight through the rounding (tools/qat_train.py does the same for the MLP).

Matrix products go to cuBLAS (tools/cublas.py); the recurrences, quantizers and the optimizer are Numba CUDA kernels.
Data are read shard by shard from disk (bench/prepare_data_v2.py + `lorapack feats`): B parallel streams walk through documents, the
recurrent state is carried across windows and reset at document starts. The run is resumable: a checkpoint (weights, Adam state, step,
position of every stream, recurrent states) is written every --ckpt-every seconds, and the learning rate depends on the step only.

    python tools/train_rec.py --shards <v2>/shards --out <dir> --bytes 8e9 [--val <v2>/val/val] [--max-shards 16]
    python tools/train_rec.py --out <dir>                 (resume: the settings of the run are kept in <dir>/run.json)
"""
import argparse, glob, json, math, os, queue, struct, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import warnings

import numpy as np
from numba import cuda, float32, int32

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cublas  # noqa: E402
warnings.filterwarnings("ignore", message=".*Grid size.*")        # small one-off kernels
from gpu_train import NB, NONE, NP, VOCAB, k_gather, k_logit_bias, k_scatter, k_softmax_xent, k_wb_grad  # noqa: E402

K = 12                  # context bytes
SLOTS = K + 2 * NP      # 38 input slots
DE = 16                 # embedding width
S_CLIP, F_CLIP = 4.0, 6.0
PRE_STEP, PRE_CLIP = 64.0, 12.0    # the gate's sigmoid is a table over pre-activations in steps of 1/64, clipped to +-12
CMAX = 32767.0 / 32768.0
S_KEEP = 3.0            # the range penalty starts here, a little inside the stream's clip


# ------------------------------------------------------------------------------------------------ parameters
def layout(L, D, F):
    off, lay = 0, {}

    def add(name, *shape):
        nonlocal off
        lay[name] = (off, shape)
        off += int(np.prod(shape))

    add("emb", VOCAB, DE); add("pemb", NP * VOCAB, DE); add("bemb", NP * NB, DE)
    add("win", D, SLOTS * DE); add("bin", D)
    for l in range(L):
        add(f"wg{l}", 2 * D, 2 * D); add(f"bg{l}", 2 * D)
        add(f"wo{l}", D, D); add(f"bo{l}", D)
        add(f"w1{l}", F, D); add(f"b1{l}", F)
        add(f"w2{l}", D, F); add(f"b2{l}", D)
    add("wout", 256, D); add("bout", 256); add("wb", NP * NB)
    return lay, off


def init_params(L, D, F, seed):
    lay, n = layout(L, D, F)
    rng = np.random.default_rng(seed)
    p = np.zeros(n, np.float32)

    def fill(name, std):
        off, shape = lay[name]
        p[off:off + int(np.prod(shape))] = rng.standard_normal(int(np.prod(shape))) * std

    for name in ("emb", "pemb", "bemb"):
        fill(name, 0.4)
    fill("win", 1.0 / math.sqrt(SLOTS * DE))
    small = 1.0 / math.sqrt(2 * L)                      # the 2L contributions to the stream start small
    for l in range(L):
        fill(f"wg{l}", 1.0 / math.sqrt(2 * D))
        fill(f"wo{l}", small / math.sqrt(D))
        fill(f"w1{l}", 1.4 / math.sqrt(D))
        fill(f"w2{l}", small / math.sqrt(F))
        off = lay[f"bg{l}"][0]                          # gate biases spread the channels over short and long memories
        p[off:off + D] = rng.permutation(np.linspace(-5.0, 1.0, D))
    fill("wout", 1.0 / math.sqrt(D))
    return p


def quant_groups(lay, L):
    """(name, rows, cols) of every weight matrix that is stored as int8 with per-row scales."""
    names = ["win"] + [f"{w}{l}" for l in range(L) for w in ("wg", "wo", "w1", "w2")] + ["wout"]
    return [(n,) + lay[n][1] for n in names]


def host_scales(p, lay, groups):
    """One scale per row of every weight matrix (concatenated in `groups` order), then the shared embedding scale."""
    out = []
    for name, r, c in groups:
        off = lay[name][0]
        out.append(np.maximum(np.abs(p[off:off + r * c].reshape(r, c)).max(1), 1e-8) / 127.0)
    ne = lay["win"][0]                                  # the embeddings are the first tensors
    out.append(np.array([max(float(np.abs(p[:ne]).max()), 1e-8) / 127.0]))
    return np.concatenate(out).astype(np.float32)


# ------------------------------------------------------------------------------------------------ kernels
@cuda.jit
def k_fq_rows(W, S, Q, so, rows, cols):
    i = cuda.grid(1)
    if i < rows * cols:
        r = i // cols
        c = i % cols
        s = S[so + r]
        v = W[r, c] / s
        v = 127.0 if v > 127.0 else (-127.0 if v < -127.0 else v)
        Q[r, c] = math.floor(v + 0.5) * s


@cuda.jit
def k_fq_flat(W, S, Q, so, n):
    i = cuda.grid(1)
    if i < n:
        s = S[so]
        v = W[i] / s
        v = 127.0 if v > 127.0 else (-127.0 if v < -127.0 else v)
        Q[i] = math.floor(v + 0.5) * s


@cuda.jit
def k_act(X, Y, lo, hi, step):
    """Y = X clipped to [lo, hi] and rounded to multiples of `step` (step 0: no rounding)."""
    c, r = cuda.grid(2)
    if r < X.shape[0] and c < X.shape[1]:
        v = X[r, c]
        v = hi if v > hi else (lo if v < lo else v)
        if step > 0.0:
            v = math.floor(v / step + float32(0.5)) * step
        Y[r, c] = v


@cuda.jit
def k_addbias(X, P, off):
    c, r = cuda.grid(2)
    if r < X.shape[0] and c < X.shape[1]:
        X[r, c] += P[off + c]


@cuda.jit
def k_shift_in(A, aprev, reset, G, B, T, D):
    """G[row] = [a_t, a_t-1]; a_t-1 is zero at a document start and comes from the previous window at t = 0."""
    i = cuda.grid(1)
    if i < B * T * D:
        row = i // D
        c = i % D
        b = row // T
        t = row % T
        G[row, c] = A[row, c]
        v = float32(0.0)
        if reset[row] == 0:
            v = A[row - 1, c] if t > 0 else aprev[b, c]
        G[row, D + c] = v


@cuda.jit
def k_last(A, out, B, T, D):
    i = cuda.grid(1)
    if i < B * D:
        b = i // D
        c = i % D
        out[b, c] = A[b * T + T - 1, c]


@cuda.jit
def k_scan(Pre, Z, C, H, h0, reset, hlast, B, T, D, quant):
    """One thread per (stream, channel): h_t = h_t-1 + z_t (c_t - h_t-1) over the window."""
    i = cuda.grid(1)
    if i < B * D:
        b = i // D
        ch = i % D
        h = h0[b, ch]
        for t in range(T):
            row = b * T + t
            if reset[row] != 0:
                h = float32(0.0)
            pz = Pre[row, ch]
            if quant != 0:
                pz = math.floor(pz * 64.0 + 0.5) / 64.0
                pz = 12.0 if pz > 12.0 else (-12.0 if pz < -12.0 else pz)
            z = float32(1.0) / (float32(1.0) + math.exp(-pz))
            c = Pre[row, D + ch]
            c = float32(CMAX) if c > CMAX else (float32(-1.0) if c < -1.0 else c)
            h = h + z * (c - h)
            Z[row, ch] = z
            C[row, ch] = c
            H[row, ch] = h
        hlast[b, ch] = h


@cuda.jit
def k_scan_bwd(dH, Pre, Z, C, H, h0, reset, dPre, B, T, D):
    i = cuda.grid(1)
    if i < B * D:
        b = i // D
        ch = i % D
        g = float32(0.0)
        for k in range(T):
            t = T - 1 - k
            row = b * T + t
            g += dH[row, ch]
            z = Z[row, ch]
            c = C[row, ch]
            hp = float32(0.0)
            if reset[row] == 0:
                hp = H[row - 1, ch] if t > 0 else h0[b, ch]
            dPre[row, ch] = g * (c - hp) * z * (float32(1.0) - z)
            pc = Pre[row, D + ch]
            dPre[row, D + ch] = g * z if (pc < 1.0 and pc > -1.0) else float32(0.0)
            g = float32(0.0) if reset[row] != 0 else g * (float32(1.0) - z)


@cuda.jit
def k_shift_back(dG, reset, dS, S, B, T, D):
    """dS += d/da from both halves of G (a_t used at t, and as a_t-1 at t+1), passed through the stream's clip."""
    i = cuda.grid(1)
    if i < B * T * D:
        row = i // D
        c = i % D
        t = row % T
        v = dG[row, c]
        if t + 1 < T and reset[row + 1] == 0:
            v += dG[row + 1, D + c]
        s = S[row, c]
        if s <= 4.0 and s >= -4.0:
            dS[row, c] += v


@cuda.jit
def k_add_masked(dX, X, dS, lo, hi):
    """dS += dX where lo <= X <= hi (the gradient through a clipped activation)."""
    c, r = cuda.grid(2)
    if r < X.shape[0] and c < X.shape[1]:
        if X[r, c] >= lo and X[r, c] <= hi:
            dS[r, c] += dX[r, c]


@cuda.jit
def k_range(X, dX, lim, coef, off):
    """dX += coef * (X - clip(X, -lim, lim)) from column `off` on: the gradient of the penalty that keeps X in range."""
    c, r = cuda.grid(2)
    if r < X.shape[0] and off + c < X.shape[1]:
        v = X[r, off + c]
        if v > lim:
            dX[r, off + c] += coef * (v - lim)
        elif v < -lim:
            dX[r, off + c] += coef * (v + lim)


@cuda.jit
def k_decay(W, factor, n):
    i = cuda.grid(1)
    if i < n:
        W[i] *= factor


@cuda.jit
def k_mask_open(D, X, lo, hi):
    """D = 0 where X is not strictly inside (lo, hi)."""
    c, r = cuda.grid(2)
    if r < X.shape[0] and c < X.shape[1]:
        if not (X[r, c] > lo and X[r, c] < hi):
            D[r, c] = float32(0.0)


@cuda.jit
def k_zero(a):
    i = cuda.grid(1)
    if i < a.shape[0]:
        a[i] = 0


@cuda.jit
def k_copy2(src, dst):
    c, r = cuda.grid(2)
    if r < src.shape[0] and c < src.shape[1]:
        dst[r, c] = src[r, c]


@cuda.jit
def k_sumsq(G, out, n):
    tid = cuda.threadIdx.x
    a = float32(0.0)
    i = cuda.blockIdx.x * 256 + tid
    while i < n:
        a += G[i] * G[i]
        i += cuda.gridDim.x * 256
    cuda.atomic.add(out, 0, a)


@cuda.jit
def k_adam(P, G, M, V, n, lr, b1, b2, c1, c2, gscale):
    i = cuda.grid(1)
    if i < n:
        g = G[i] * gscale
        m = b1 * M[i] + (float32(1.0) - b1) * g
        v = b2 * V[i] + (float32(1.0) - b2) * g * g
        M[i] = m
        V[i] = v
        P[i] -= lr * (m * c1) / (math.sqrt(v * c2) + float32(1e-8))


def g1(n):
    return ((n + 255) // 256, 256)


def g2(a):
    """Launch size for an element-wise kernel over the 2-D array a."""
    return ((a.shape[1] + 63) // 64, (a.shape[0] + 3) // 4), (64, 4)


# ------------------------------------------------------------------------------------------------ network
class Net:
    def __init__(self, L=6, D=256, F=1152, B=96, T=256, seed=42, quant=True, params=None, reg_stream=0.0, reg_cand=0.0, wd=0.0):
        self.L, self.D, self.F, self.B, self.T, self.quant = L, D, F, B, T, quant
        self.reg_stream, self.reg_cand, self.wd = reg_stream, reg_cand, wd
        N = self.N = B * T
        self.lay, self.n = layout(L, D, F)
        self.groups = quant_groups(self.lay, L)
        p = init_params(L, D, F, seed) if params is None else params
        assert len(p) == self.n
        self.P = cuda.to_device(p)
        self.G, self.M, self.V = (cuda.to_device(np.zeros(self.n, np.float32)) for _ in range(3))
        self.Q = cuda.to_device(p.copy())
        self.scales = cuda.to_device(host_scales(p, self.lay, self.groups))
        arr = lambda *s: cuda.device_array(s, np.float32)
        self.X = arr(N, SLOTS * DE)
        self.dX = arr(N, SLOTS * DE)
        self.lays = []
        for _ in range(L):
            self.lays.append(dict(Sin=arr(N, D), Gin=arr(N, 2 * D), Pre=arr(N, 2 * D), Z=arr(N, D), C=arr(N, D), H=arr(N, D), O=arr(N, D),
                                  Smid=arr(N, D), A2=arr(N, D), Fa=arr(N, F)))
        self.S, self.Af = arr(N, D), arr(N, D)
        self.dS, self.dPre, self.dG, self.dFa, self.dA = arr(N, D), arr(N, 2 * D), arr(N, 2 * D), arr(N, F), arr(N, D)
        self.LG, self.DLG = arr(N, 256), arr(N, 256)
        self.A = arr(N, D)
        self.ones = cuda.to_device(np.ones((N, 1), np.float32))
        self.h0 = cuda.to_device(np.zeros((L, B, D), np.float32))
        self.ap = cuda.to_device(np.zeros((L, B, D), np.float32))
        self.h1, self.a1 = arr(L, B, D), arr(L, B, D)
        sb = [0] * K + [self.lay["pemb"][0] + m * VOCAB * DE for m in range(NP)] + [self.lay["bemb"][0] + m * NB * DE for m in range(NP)]
        self.slot_base = cuda.to_device(np.array(sb, np.int32))
        self.tok = cuda.device_array((N, SLOTS), np.int32)
        self.tgt = cuda.device_array(N, np.int32)
        self.reset = cuda.device_array(N, np.int32)
        self.loss = cuda.device_array(1, np.float32)
        self.sq = cuda.device_array(1, np.float32)
        self.t = 0

    def view(self, a, name):
        off, shape = self.lay[name]
        return a[off:off + int(np.prod(shape))].reshape(shape)

    def refresh_scales(self):
        self.scales.copy_to_device(host_scales(self.P.copy_to_host(), self.lay, self.groups))

    def quantize_weights(self):
        if not self.quant:
            k_copy1[g1(self.n)](self.P, self.Q, self.n)
            return
        k_copy1[g1(self.n)](self.P, self.Q, self.n)           # biases stay in float
        so = 0
        for name, r, c in self.groups:
            k_fq_rows[g1(r * c)](self.view(self.P, name), self.scales, self.view(self.Q, name), so, r, c)
            so += r
        ne = self.lay["win"][0]
        k_fq_flat[g1(ne)](self.P[0:ne], self.scales, self.Q[0:ne], so, ne)

    def act(self, src, dst, lo, hi, levels, m):
        step = float32(levels) if self.quant else float32(0.0)
        k_act[g2(src)](src, dst, float32(lo), float32(hi), step)

    def product(self, X, name, Y, bias=None, beta=0.0):
        """Y = X @ W^T (+ bias), or Y += ... with beta = 1."""
        cublas.gemm(X, self.view(self.Q, name), Y, tb=True, beta=beta)
        if bias is not None:
            k_addbias[g2(Y)](Y, self.Q, self.lay[bias][0])

    def forward(self, tok, reset):
        """Fills self.LG for the window; leaves the new recurrent states in self.h1 / self.a1."""
        N, B, T, D, F = self.N, self.B, self.T, self.D, self.F
        self.tok.copy_to_device(tok)
        self.reset.copy_to_device(reset)
        self.quantize_weights()
        k_gather[g1(N * SLOTS * DE)](self.Q, self.tok, self.slot_base, self.X, N, SLOTS, DE)
        self.product(self.X, "win", self.S, bias="bin")
        sa = S_CLIP / 127.0
        for l in range(self.L):
            c = self.lays[l]
            k_copy2[g2(self.S)](self.S, c["Sin"])
            self.act(self.S, self.A, -S_CLIP, S_CLIP, sa, D)
            k_shift_in[g1(N * D)](self.A, self.ap[l], self.reset, c["Gin"], B, T, D)
            k_last[g1(B * D)](self.A, self.a1[l], B, T, D)
            self.product(c["Gin"], f"wg{l}", c["Pre"], bias=f"bg{l}")
            k_scan[g1(B * D)](c["Pre"], c["Z"], c["C"], c["H"], self.h0[l], self.reset, self.h1[l], B, T, D, int(self.quant))
            self.act(c["H"], c["O"], -1.0, 1.0, 1.0 / 127.0, D)
            self.product(c["O"], f"wo{l}", self.S, beta=1.0)
            k_addbias[g2(self.S)](self.S, self.Q, self.lay[f"bo{l}"][0])
            k_copy2[g2(self.S)](self.S, c["Smid"])
            self.act(self.S, c["A2"], -S_CLIP, S_CLIP, sa, D)
            self.product(c["A2"], f"w1{l}", c["Fa"], bias=f"b1{l}")
            self.act(c["Fa"], c["Fa"], 0.0, F_CLIP, F_CLIP / 127.0, F)
            self.product(c["Fa"], f"w2{l}", self.S, beta=1.0)
            k_addbias[g2(self.S)](self.S, self.Q, self.lay[f"b2{l}"][0])
        self.act(self.S, self.Af, -S_CLIP, S_CLIP, sa, D)
        self.product(self.Af, "wout", self.LG, bias="bout")
        k_logit_bias[g1(N * NP)](self.Q, self.tok, self.LG, self.lay["wb"][0], N, K)

    def carry(self):
        k_copy3[g1(self.L * self.B * self.D)](self.h1, self.h0)
        k_copy3[g1(self.L * self.B * self.D)](self.a1, self.ap)

    def xent(self, tgt):
        """Summed -ln p over the window; fills self.DLG with the gradient of the mean."""
        self.tgt.copy_to_device(tgt)
        k_zero[g1(1)](self.loss)
        k_softmax_xent[self.N, 256](self.LG, self.tgt, self.DLG, self.loss, self.N)
        return self.loss

    def keep_in_range(self, X, dX, lim, coef, off=0):
        if coef > 0.0:
            k_range[((X.shape[1] - off + 63) // 64, (X.shape[0] + 3) // 4), (64, 4)](X, dX, float32(lim), float32(coef / self.N), off)

    def wgrad(self, dY, X, name, bias=None):
        cublas.gemm(dY, X, self.view(self.G, name), ta=True)
        if bias is not None:
            off = self.lay[bias][0]                              # column sums of dY = ones^T dY
            cublas.gemm(self.ones, dY, self.G[off:off + dY.shape[1]].reshape(1, dY.shape[1]), ta=True)

    def backward(self):
        N, B, T, D, F = self.N, self.B, self.T, self.D, self.F
        k_zero[g1(self.n)](self.G)
        self.wgrad(self.DLG, self.Af, "wout", bias="bout")
        k_wb_grad[g1(N * NP)](self.G, self.tok, self.DLG, self.lay["wb"][0], N, K)
        cublas.gemm(self.DLG, self.view(self.Q, "wout"), self.dA)
        k_zero2[g2(self.dS)](self.dS)
        k_add_masked[g2(self.dS)](self.dA, self.S, self.dS, float32(-S_CLIP), float32(S_CLIP))
        self.keep_in_range(self.S, self.dS, S_KEEP, self.reg_stream)
        for l in reversed(range(self.L)):
            c = self.lays[l]
            # channel mix
            self.wgrad(self.dS, c["Fa"], f"w2{l}", bias=f"b2{l}")
            cublas.gemm(self.dS, self.view(self.Q, f"w2{l}"), self.dFa)
            k_mask_open[g2(self.dFa)](self.dFa, c["Fa"], float32(0.0), float32(F_CLIP))
            self.wgrad(self.dFa, c["A2"], f"w1{l}", bias=f"b1{l}")
            cublas.gemm(self.dFa, self.view(self.Q, f"w1{l}"), self.dA)
            k_add_masked[g2(self.dS)](self.dA, c["Smid"], self.dS, float32(-S_CLIP), float32(S_CLIP))
            self.keep_in_range(c["Smid"], self.dS, S_KEEP, self.reg_stream)
            # time mix
            self.wgrad(self.dS, c["O"], f"wo{l}", bias=f"bo{l}")
            cublas.gemm(self.dS, self.view(self.Q, f"wo{l}"), self.dA)                 # dA = dL/dh here
            k_scan_bwd[g1(B * D)](self.dA, c["Pre"], c["Z"], c["C"], c["H"], self.h0[l], self.reset, self.dPre, B, T, D)
            self.keep_in_range(c["Pre"], self.dPre, 1.0, self.reg_cand, D)
            self.wgrad(self.dPre, c["Gin"], f"wg{l}", bias=f"bg{l}")
            cublas.gemm(self.dPre, self.view(self.Q, f"wg{l}"), self.dG)
            k_shift_back[g1(N * D)](self.dG, self.reset, self.dS, c["Sin"], B, T, D)
            self.keep_in_range(c["Sin"], self.dS, S_KEEP, self.reg_stream)
        cublas.gemm(self.dS, self.view(self.Q, "win"), self.dX)
        self.wgrad(self.dS, self.X, "win", bias="bin")
        k_scatter[g1(N * SLOTS * DE)](self.G, self.tok, self.slot_base, self.dX, N, SLOTS, DE)

    def step(self, lr, clip=1.0, beta1=0.9, beta2=0.99):
        k_zero[g1(1)](self.sq)
        k_sumsq[256, 256](self.G, self.sq, self.n)
        norm = math.sqrt(float(self.sq.copy_to_host()[0]))
        gs = min(1.0, clip / (norm + 1e-9))
        self.t += 1
        k_adam[g1(self.n)](self.P, self.G, self.M, self.V, self.n, float32(lr), float32(beta1), float32(beta2),
                           float32(1.0 / (1.0 - beta1 ** self.t)), float32(1.0 / (1.0 - beta2 ** self.t)), float32(gs))
        if self.wd > 0.0:                                        # decoupled weight decay, matrices and embeddings only
            ne = self.lay["win"][0]
            k_decay[g1(ne)](self.P[0:ne], float32(1.0 - lr * self.wd), ne)
            for name, r, c in self.groups:
                off = self.lay[name][0]
                k_decay[g1(r * c)](self.P[off:off + r * c], float32(1.0 - lr * self.wd), r * c)
        return norm


@cuda.jit
def k_copy1(src, dst, n):
    i = cuda.grid(1)
    if i < n:
        dst[i] = src[i]


@cuda.jit
def k_copy3(src, dst):
    i = cuda.grid(1)
    l, b, d = src.shape
    if i < l * b * d:
        dst[i // (b * d), (i // d) % b, i % d] = src[i // (b * d), (i // d) % b, i % d]


@cuda.jit
def k_zero2(a):
    c, r = cuda.grid(2)
    if r < a.shape[0] and c < a.shape[1]:
        a[r, c] = 0.0


# ------------------------------------------------------------------------------------------------ data
class Shard:
    def __init__(self, path):
        self.bytes = np.fromfile(path + ".bytes", np.uint8)
        self.feats = np.fromfile(path + ".feats", np.uint16).reshape(-1, NP)
        self.starts = np.fromfile(path + ".docs", np.uint64).astype(np.int64)
        assert len(self.feats) == len(self.bytes) == self.starts[-1], path


def fill(tok, tgt, sh, ds, off):
    """Slots and targets of len(tgt) positions of the document that starts at `ds`, from offset `off` in it."""
    n = len(tgt)
    lo = ds + off
    tgt[:] = sh.bytes[lo:lo + n]
    pad = max(0, K - off)                       # before the start of the document: 256
    hist = np.full(K + n, 256, np.int32)
    hist[pad:] = sh.bytes[lo - (K - pad):lo + n]
    for j in range(K):
        tok[:, j] = hist[K - 1 - j:K - 1 - j + n]
    f = sh.feats[lo:lo + n].astype(np.int32)
    tok[:, K:K + NP] = f & 0x1FF
    tok[:, K + NP:] = f >> 9


class Streams:
    """B streams reading documents from a sequence of shards. Position state is small and goes into the checkpoint."""

    def __init__(self, paths, B, seed=1, state=None):
        self.paths, self.B, self.seed = paths, B, seed
        self.cache, self.lock, self.loader = {}, threading.Lock(), ThreadPoolExecutor(1)   # shard -> future, one reader thread
        self.pos = [None] * B                       # (shard index, document, offset inside it)
        self.next_shard, self.next_doc = 0, 0       # the next unread document
        if state is not None:
            self.pos = [tuple(int(v) for v in r) if r[0] >= 0 else None for r in state["pos"]]
            self.next_shard, self.next_doc = int(state["cursor"][0]), int(state["cursor"][1])

    def state(self):
        return {"pos": np.array([p if p is not None else (-1, -1, -1) for p in self.pos], np.int64),
                "cursor": np.array([self.next_shard, self.next_doc], np.int64)}

    def prefetch(self, i):
        with self.lock:
            if i not in self.cache:
                self.cache[i] = self.loader.submit(Shard, self.paths[i % len(self.paths)])
            return self.cache[i]

    def shard(self, i):
        return self.prefetch(i).result()

    def order(self, i, ndocs):
        return np.random.default_rng([self.seed, i]).permutation(ndocs)

    def take(self):
        while True:
            sh = self.shard(self.next_shard)
            n = len(sh.starts) - 1
            if self.next_doc < n:
                d = int(self.order(self.next_shard, n)[self.next_doc])
                self.next_doc += 1
                if sh.starts[d + 1] > sh.starts[d]:
                    return (self.next_shard, d, 0)
                continue
            self.next_shard += 1
            self.next_doc = 0
            self.prefetch(self.next_shard + 1)
            keep = {p[0] for p in self.pos if p is not None} | {self.next_shard, self.next_shard + 1}
            with self.lock:
                for k in [k for k in self.cache if k not in keep]:
                    del self.cache[k]

    def batch(self, T):
        B = self.B
        tok = np.empty((B, T, SLOTS), np.int32)
        tgt = np.empty((B, T), np.int32)
        reset = np.zeros((B, T), np.int32)
        for b in range(B):
            t = 0
            while t < T:
                if self.pos[b] is None:
                    self.pos[b] = self.take()
                i, d, off = self.pos[b]
                sh = self.shard(i)
                ds, de = int(sh.starts[d]), int(sh.starts[d + 1])
                n = min(T - t, de - ds - off)
                if off == 0:
                    reset[b, t] = 1
                fill(tok[b, t:t + n], tgt[b, t:t + n], sh, ds, off)
                t += n
                off += n
                self.pos[b] = None if ds + off >= de else (i, d, off)
        return tok.reshape(B * T, SLOTS), tgt.reshape(B * T), reset.reshape(B * T)


# ------------------------------------------------------------------------------------------------ evaluation
def read_tree(root):
    out = {}
    for d in sorted(os.listdir(root)):
        dd = os.path.join(root, d)
        if os.path.isdir(dd):
            out[d] = [os.path.join(dd, f) for f in sorted(os.listdir(dd))]
    return out


class ValSet:
    """The validation files as fixed windows. Files are cut into pieces of at most PIECE bytes so that the streams get similar loads
    (the recurrent state and the context bytes restart at each piece; the predictor features are those of the whole file)."""

    PIECE = 1 << 16

    def __init__(self, prefix, B, T):
        sh = Shard(prefix)
        docs = [(p, min(p + self.PIECE, int(b))) for a, b in zip(sh.starts[:-1], sh.starts[1:]) for p in range(int(a), int(b), self.PIECE)]
        queues = [[] for _ in range(B)]
        load = [0] * B
        for a, b in sorted(docs, key=lambda d: d[0] - d[1]):
            i = load.index(min(load))
            queues[i].append((a, b))
            load[i] += b - a
        W = (max(load) + T - 1) // T
        self.windows = []
        cur = [(0, 0)] * B
        for _ in range(W):
            tok = np.zeros((B, T, SLOTS), np.int32)
            tgt = np.zeros((B, T), np.int32)
            reset = np.zeros((B, T), np.int32)
            mask = np.zeros((B, T), bool)
            for s in range(B):
                q, off = cur[s]
                t = 0
                while t < T and q < len(queues[s]):
                    a, b = queues[s][q]
                    n = min(T - t, b - a - off)
                    if off == 0:
                        reset[s, t] = 1
                    fill(tok[s, t:t + n], tgt[s, t:t + n], sh, a, off)
                    mask[s, t:t + n] = True
                    t += n
                    off += n
                    if off == b - a:
                        q, off = q + 1, 0
                cur[s] = (q, off)
            self.windows.append((tok.reshape(-1, SLOTS), tgt.reshape(-1), reset.reshape(-1), mask.reshape(-1)))
        self.n = sum(b - a for a, b in docs)


@cuda.jit
def k_nll(LG, tgt, out):
    """out[row] = -ln p(target) for every row."""
    r = cuda.grid(1)
    if r < LG.shape[0]:
        mx = LG[r, 0]
        for c in range(1, 256):
            if LG[r, c] > mx:
                mx = LG[r, c]
        s = float32(0.0)
        for c in range(256):
            s += math.exp(LG[r, c] - mx)
        out[r] = math.log(s) - (LG[r, tgt[r]] - mx)


def evaluate(net, val):
    """Bits per byte of the simulation (fake-quantized forward, float softmax, no escape). Leaves training state untouched."""
    h0, ap = net.h0.copy_to_host(), net.ap.copy_to_host()
    net.h0.copy_to_device(np.zeros_like(h0))
    net.ap.copy_to_device(np.zeros_like(ap))
    nll = cuda.device_array(net.N, np.float32)
    total = 0.0
    for tok, tgt, reset, mask in val.windows:
        net.forward(tok, reset)
        net.tgt.copy_to_device(tgt)
        k_nll[g1(net.N)](net.LG, net.tgt, nll)
        total += float(nll.copy_to_host()[mask].sum(dtype=np.float64))
        net.carry()
    net.h0.copy_to_device(h0)
    net.ap.copy_to_device(ap)
    return total / val.n / math.log(2)


# ------------------------------------------------------------------------------------------------ export
def export(net, path):
    """The integer model (file NCR1) read by src/rec.rs. See that file for the formulas; `SH` = 30 is the fixed-point shift."""
    p = net.P.copy_to_host().astype(np.float64)
    lay, L, D, F = net.lay, net.L, net.D, net.F
    sc = host_scales(p.astype(np.float32), lay, net.groups).astype(np.float64)
    scales, so = {}, 0
    for name, r, c in net.groups:
        scales[name] = sc[so:so + r]
        so += r
    se = sc[so]

    def get(name):
        off, shape = lay[name]
        return p[off:off + int(np.prod(shape))].reshape(shape)

    def i8(name):
        return np.clip(np.floor(get(name) / scales[name][:, None] + 0.5), -127, 127).astype(np.int8)

    def mult(x):
        return np.floor(x * (1 << 30) + 0.5).astype(np.int64)

    def bias(x):
        return np.floor(x + 0.5).astype(np.int64)

    sa, sf, so8 = S_CLIP / 127.0, F_CLIP / 127.0, 1.0 / 127.0
    out = bytearray(b"NCR1")
    out += struct.pack("<8I", 1, K, DE, D, F, L, 30, 16)          # version, context, embedding, width, ffn, layers, shift, stream bits
    for name in ("emb", "pemb", "bemb"):
        out += np.clip(np.floor(get(name) / se + 0.5), -127, 127).astype(np.int8).tobytes()
    out += i8("win").tobytes() + mult(scales["win"] * se * 65536).tobytes() + bias(get("bin") * 65536).tobytes()
    for l in range(L):
        sg, bg = scales[f"wg{l}"], get(f"bg{l}")
        out += i8(f"wg{l}").tobytes()
        out += mult(sg[:D] * sa * PRE_STEP).tobytes() + bias(bg[:D] * PRE_STEP).tobytes()
        out += mult(sg[D:] * sa * 32768).tobytes() + bias(bg[D:] * 32768).tobytes()
        out += i8(f"wo{l}").tobytes() + mult(scales[f"wo{l}"] * so8 * 65536).tobytes() + bias(get(f"bo{l}") * 65536).tobytes()
        out += i8(f"w1{l}").tobytes() + mult(scales[f"w1{l}"] * sa / sf).tobytes() + bias(get(f"b1{l}") / sf).tobytes()
        out += i8(f"w2{l}").tobytes() + mult(scales[f"w2{l}"] * sf * 65536).tobytes() + bias(get(f"b2{l}") * 65536).tobytes()
    sw = scales["wout"]
    out += i8("wout").tobytes() + mult(sw * sa * 32).tobytes() + bias(get("bout") / (sw * sa)).tobytes()
    out += np.floor(get("wb") * 32 + 0.5).astype(np.int32).tobytes()
    out += np.floor(32768.0 / (1.0 + np.exp(-np.arange(-768, 769) / PRE_STEP)) + 0.5).astype(np.int32).tobytes()   # sigmoid table
    out += np.floor((1 << 24) * np.exp(-np.arange(768) / 32.0) + 0.5).astype(np.uint32).tobytes()                  # exp table
    with open(path + ".tmp", "wb") as f:
        f.write(out)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------------------------------------ training
def save_ckpt(path, net, streams, step, seen):
    st = streams.state()
    with open(path + ".tmp", "wb") as f:
        np.savez(f, P=net.P.copy_to_host(), M=net.M.copy_to_host(), V=net.V.copy_to_host(), h0=net.h0.copy_to_host(), ap=net.ap.copy_to_host(),
                 scales=net.scales.copy_to_host(), step=step, adam_t=net.t, seen=seen, pos=st["pos"], cursor=st["cursor"],
                 cfg=np.array([net.L, net.D, net.F, net.B, net.T]))
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.replace(path, path + ".prev")      # keep one older checkpoint in case the newest is damaged by a power cut
    os.replace(path + ".tmp", path)


def load_ckpt(path):
    for p in (path, path + ".prev"):
        if os.path.exists(p):
            try:
                z = np.load(p)
                return {k: z[k] for k in z.files}
            except Exception as e:  # noqa: BLE001
                print(f"checkpoint {p} is unreadable ({e})", flush=True)
    return None


def lr_at(step, steps, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    x = min(1.0, (step - warmup) / max(1, steps - warmup))
    return base * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards"); ap.add_argument("--out", required=True); ap.add_argument("--val", help="prefix of the validation set (.bytes/.feats/.docs)")
    ap.add_argument("--bytes", type=float, default=8e9, help="training positions of the whole run (defines the schedule)")
    ap.add_argument("--max-shards", type=int, default=0, help="train only on the first n shards")
    ap.add_argument("--layers", type=int, default=6); ap.add_argument("--width", type=int, default=256); ap.add_argument("--ffn", type=int, default=1152)
    ap.add_argument("--batch", type=int, default=96); ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=float, default=900.0); ap.add_argument("--eval-every", type=float, default=3600.0)
    ap.add_argument("--reg-stream", type=float, default=0.1, help="penalty on stream values outside +-3")
    ap.add_argument("--reg-cand", type=float, default=0.01, help="penalty on candidate pre-activations outside +-1")
    ap.add_argument("--wd", type=float, default=0.05, help="weight decay (times the learning rate, per step)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stop-after", type=int, default=0, help="stop (with a checkpoint) after this many steps of this invocation")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lock = open(os.path.join(a.out, "lock"), "a")           # two trainers must never write the same run
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"{a.out}: another trainer is already running this run")
    run = os.path.join(a.out, "run.json")
    if os.path.exists(run):             # resume: what defines the run comes from its first start
        with open(run) as f:
            vars(a).update(json.load(f))
    else:
        assert a.shards, "--shards required to start a run"
        with open(run, "w") as f:
            json.dump({k: getattr(a, k) for k in ("shards", "val", "bytes", "max_shards", "lr", "warmup", "seed", "reg_stream", "reg_cand", "wd")}, f, indent=1)
    paths = sorted(p[:-6] for p in glob.glob(os.path.join(a.shards, "*.bytes")))
    if a.max_shards:
        paths = paths[:a.max_shards]
    assert paths, "no shards"
    ck = os.path.join(a.out, "ckpt.npz")
    s = load_ckpt(ck)
    if s is not None:
        L, D, F, B, T = (int(v) for v in s["cfg"])
    else:
        L, D, F, B, T = a.layers, a.width, a.ffn, a.batch, a.window
    steps = int(math.ceil(a.bytes / (B * T)))
    net = Net(L, D, F, B, T, a.seed, quant=True, params=None if s is None else s["P"],
              reg_stream=a.reg_stream, reg_cand=a.reg_cand, wd=a.wd)
    streams = Streams(paths, B, a.seed, state=None if s is None else s)
    step, seen = 0, 0
    if s is not None:
        net.M.copy_to_device(s["M"]); net.V.copy_to_device(s["V"]); net.h0.copy_to_device(s["h0"]); net.ap.copy_to_device(s["ap"])
        step, net.t, seen = int(s["step"]), int(s["adam_t"]), int(s["seen"])
        net.scales.copy_to_device(s["scales"])             # not recomputed here: they change every 20th step only
        print(f"resumed at step {step}/{steps} ({seen / 1e9:.3f} GB seen)", flush=True)
    print(f"{net.n:,} parameters ({L} layers, width {D}, ffn {F}); batch {B} x {T}; {steps} steps for {a.bytes / 1e9:.2f} GB; {len(paths)} shards", flush=True)
    val = ValSet(a.val, B, T) if a.val else None
    # batches are prepared by a thread; each carries the stream position to resume from if the run stops right after it
    q = queue.Queue(maxsize=3)
    stop = threading.Event()

    def producer():
        while not stop.is_set():
            try:
                item = streams.batch(T) + (streams.state(),)
            except Exception as e:  # noqa: BLE001
                q.put(e)
                return
            while not stop.is_set():
                try:
                    q.put(item, timeout=1.0)
                    break
                except queue.Full:
                    pass

    threading.Thread(target=producer, daemon=True).start()
    start = last_ck = last_ev = time.time()
    best_path = os.path.join(a.out, "best.txt")
    best = float(open(best_path).read()) if os.path.exists(best_path) else math.inf
    acc = cuda.to_device(np.zeros(1, np.float32))
    ls, nls, done, last_state = 0.0, 0, 0, streams.state()

    class _S:  # the state that belongs to the last batch actually trained on
        def state(self_inner):
            return last_state

    def checkpoint():
        save_ckpt(ck, net, _S(), step, seen)
        export(net, os.path.join(a.out, "model.ncr"))
        print(f"  checkpoint saved at step {step}", flush=True)

    def validate(label):
        nonlocal best
        bpb = evaluate(net, val)
        print(f"{label} at step {step}: {bpb:.4f} bits/byte (simulation)", flush=True)
        if bpb < best:
            best = bpb
            export(net, os.path.join(a.out, "best.ncr"))
            with open(best_path, "w") as f:
                f.write(f"{bpb:.6f}")

    while step < steps:
        item = q.get()
        if isinstance(item, Exception):
            raise item
        tok, tgt, reset, last_state = item
        if step % 20 == 0:
            net.refresh_scales()
        net.forward(tok, reset)
        loss = net.xent(tgt)
        k_accum[1, 1](loss, acc)
        net.backward()
        net.carry()
        norm = net.step(lr_at(step, steps, a.lr, a.warmup))
        step += 1
        done += 1
        seen += B * T
        nls += B * T
        if step % 50 == 0:
            ls = float(acc.copy_to_host()[0])
            acc.copy_to_device(np.zeros(1, np.float32))
            bpb = ls / nls / math.log(2)
            nls = 0
            rate = done * B * T / (time.time() - start)
            sat = float((np.abs(net.S.copy_to_host()) >= S_CLIP).mean())
            print(f"step {step:>7}/{steps}  {bpb:.3f} bits/byte  |g| {norm:.2f}  sat {sat:.2f}  lr {lr_at(step, steps, a.lr, a.warmup):.2e}  {rate / 1000:.1f}k bytes/s  "
                  f"{(steps - step) * B * T / rate / 3600:.1f} h left", flush=True)
            if not math.isfinite(bpb):
                print("loss is not finite; stopping without saving", flush=True)
                stop.set()
                sys.exit(1)
        now = time.time()
        if now - last_ck >= a.ckpt_every:
            checkpoint()
            last_ck = time.time()
        if val is not None and now - last_ev >= a.eval_every:
            validate("  validation")
            last_ev = time.time()
        if a.stop_after and done >= a.stop_after:
            break
    stop.set()
    checkpoint()
    if val is not None:
        validate("final validation")
    print("done" if step >= steps else "stopped", flush=True)


@cuda.jit
def k_accum(loss, acc):
    if cuda.grid(1) == 0:
        acc[0] += loss[0]


if __name__ == "__main__":
    main()
