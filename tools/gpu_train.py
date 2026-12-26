#!/usr/bin/env python3
"""GPU (CUDA, via Numba) trainer for the Lorapack base model.

Only *training* runs on the GPU. Coding (compress / decompress) stays on the CPU on purpose: encoder and decoder
must compute bit-identical probabilities, which the fixed-order integer-friendly CPU path guarantees and GPU
floating point (different cards, drivers, kernel selection) does not; and one byte at a time a GPU is slower than
the CPU for a model this small. The trained weights are saved in the same NCB2 format the Rust code loads.

    lorapack export-feats <train-dir> --out gpu/train      (same predictor features the CPU trainer uses)
    lorapack export-feats <val-dir>   --out gpu/val
    python tools/gpu_train.py --train gpu/train --val gpu/val --out base.ncb --k 12 --d 16 --h 384 --steps 20000

Requires numpy, numba and a CUDA toolkit. The model, initialisation, loss, Adam settings and cosine schedule
mirror src/model.rs and src/train.rs.
"""
import argparse, math, os, queue, struct, threading, time
import numpy as np
from numba import cuda, float32, int32

NP, NB, VOCAB, NONE = 13, 24, 257, 256
TS = 16


def layout(k, d, h):
    slots = k + 2 * NP
    in1 = slots * d
    L = {}
    L["emb"] = 0
    L["pemb"] = L["emb"] + VOCAB * d
    L["bemb"] = L["pemb"] + NP * VOCAB * d
    L["w1"] = L["bemb"] + NP * NB * d
    L["b1"] = L["w1"] + h * in1
    L["w2"] = L["b1"] + h
    L["b2"] = L["w2"] + h * h
    L["wo"] = L["b2"] + h
    L["bo"] = L["wo"] + 256 * h
    L["wb"] = L["bo"] + 256
    L["total"] = L["wb"] + NP * NB
    L["slots"], L["in1"] = slots, in1
    return L


# ----------------------------------------------------------------------------- kernels
@cuda.jit
def gemm_nt(A, Bm, C, bias, M, N, K, use_bias):  # C[M,N] = A[M,K] @ Bm[N,K]^T (+ bias[N])
    sA = cuda.shared.array((TS, TS), float32)
    sB = cuda.shared.array((TS, TS), float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    row = cuda.blockIdx.y * TS + ty
    col = cuda.blockIdx.x * TS + tx
    brow = cuda.blockIdx.x * TS + ty
    acc = float32(0.0)
    for t in range((K + TS - 1) // TS):
        k0 = t * TS
        sA[ty, tx] = A[row, k0 + tx] if (row < M and k0 + tx < K) else float32(0.0)
        sB[ty, tx] = Bm[brow, k0 + tx] if (brow < N and k0 + tx < K) else float32(0.0)
        cuda.syncthreads()
        for kk in range(TS):
            acc += sA[ty, kk] * sB[tx, kk]
        cuda.syncthreads()
    if row < M and col < N:
        C[row, col] = acc + (bias[col] if use_bias else float32(0.0))


@cuda.jit
def gemm_nn(A, Bm, C, M, N, K):  # C[M,N] = A[M,K] @ Bm[K,N]
    sA = cuda.shared.array((TS, TS), float32)
    sB = cuda.shared.array((TS, TS), float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    row = cuda.blockIdx.y * TS + ty
    col = cuda.blockIdx.x * TS + tx
    acc = float32(0.0)
    for t in range((K + TS - 1) // TS):
        k0 = t * TS
        sA[ty, tx] = A[row, k0 + tx] if (row < M and k0 + tx < K) else float32(0.0)
        sB[ty, tx] = Bm[k0 + ty, col] if (k0 + ty < K and col < N) else float32(0.0)
        cuda.syncthreads()
        for kk in range(TS):
            acc += sA[ty, kk] * sB[kk, tx]
        cuda.syncthreads()
    if row < M and col < N:
        C[row, col] = acc


@cuda.jit
def gemm_tn(A, Bm, C, M, N, K):  # C[M,N] = A[K,M]^T @ Bm[K,N]
    sA = cuda.shared.array((TS, TS), float32)
    sB = cuda.shared.array((TS, TS), float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    row = cuda.blockIdx.y * TS + ty
    col = cuda.blockIdx.x * TS + tx
    arow = cuda.blockIdx.y * TS + ty
    acc = float32(0.0)
    for t in range((K + TS - 1) // TS):
        k0 = t * TS
        sA[ty, tx] = A[k0 + tx, arow] if (arow < M and k0 + tx < K) else float32(0.0)
        sB[ty, tx] = Bm[k0 + ty, col] if (k0 + ty < K and col < N) else float32(0.0)
        cuda.syncthreads()
        for kk in range(TS):
            acc += sA[ty, kk] * sB[kk, tx]
        cuda.syncthreads()
    if row < M and col < N:
        C[row, col] = acc


@cuda.jit
def k_gather(P, tok, slot_base, X, B, slots, d):
    i = cuda.grid(1)
    if i < B * slots * d:
        j = i % d
        s = (i // d) % slots
        b = i // (d * slots)
        X[b, s * d + j] = P[slot_base[s] + tok[b, s] * d + j]


@cuda.jit
def k_relu(Z, H, n):
    i = cuda.grid(1)
    if i < n:
        v = Z[i]
        H[i] = v if v > 0.0 else float32(0.0)


@cuda.jit
def k_logit_bias(P, tok, LG, wb_off, B, k):
    i = cuda.grid(1)
    if i < B * NP:
        b = i // NP
        m = i % NP
        e = tok[b, k + m]
        if e != NONE:
            cuda.atomic.add(LG, (b, e), P[wb_off + m * NB + tok[b, k + NP + m]])


@cuda.jit
def k_softmax_xent(LG, target, DLG, loss, B):  # one block (256 threads) per row; DLG = (p - onehot) / B
    b = cuda.blockIdx.x
    t = cuda.threadIdx.x
    sh = cuda.shared.array(256, float32)
    v = LG[b, t]
    sh[t] = v
    cuda.syncthreads()
    s = 128
    while s > 0:
        if t < s and sh[t + s] > sh[t]:
            sh[t] = sh[t + s]
        cuda.syncthreads()
        s //= 2
    mx = sh[0]
    cuda.syncthreads()
    e = math.exp(v - mx)
    sh[t] = e
    cuda.syncthreads()
    s = 128
    while s > 0:
        if t < s:
            sh[t] += sh[t + s]
        cuda.syncthreads()
        s //= 2
    tot = sh[0]
    p = e / tot
    tg = target[b]
    if t == tg:
        cuda.atomic.add(loss, 0, -math.log(p if p > 1e-30 else 1e-30))
        DLG[b, t] = (p - 1.0) / B
    else:
        DLG[b, t] = p / B


@cuda.jit
def k_wb_grad(G, tok, DLG, wb_off, B, k):
    i = cuda.grid(1)
    if i < B * NP:
        b = i // NP
        m = i % NP
        e = tok[b, k + m]
        if e != NONE:
            cuda.atomic.add(G, wb_off + m * NB + tok[b, k + NP + m], DLG[b, e])


@cuda.jit
def k_colsum(DZ, G, off, B, N):  # G[off + n] = sum_b DZ[b, n]
    n = cuda.grid(1)
    if n < N:
        a = float32(0.0)
        for b in range(B):
            a += DZ[b, n]
        G[off + n] = a


@cuda.jit
def k_relu_bwd(D, Z, n):
    i = cuda.grid(1)
    if i < n and Z[i] <= 0.0:
        D[i] = float32(0.0)


@cuda.jit
def k_scatter(G, tok, slot_base, DX, B, slots, d):
    i = cuda.grid(1)
    if i < B * slots * d:
        j = i % d
        s = (i // d) % slots
        b = i // (d * slots)
        cuda.atomic.add(G, slot_base[s] + tok[b, s] * d + j, DX[b, s * d + j])


@cuda.jit
def k_zero(G, n):
    i = cuda.grid(1)
    if i < n:
        G[i] = float32(0.0)


@cuda.jit
def k_adam(P, G, M1, V1, n, lr, c1, c2):
    i = cuda.grid(1)
    if i < n:
        g = G[i]
        m = 0.9 * M1[i] + 0.1 * g
        v = 0.999 * V1[i] + 0.001 * g * g
        M1[i] = m
        V1[i] = v
        P[i] -= lr * (m / c1) / (math.sqrt(v / c2) + 1e-8)


def grid1(n, t=256):
    return (n + t - 1) // t, t


def grid2(M, N):
    return ((N + TS - 1) // TS, (M + TS - 1) // TS), (TS, TS)


class Net:
    def __init__(self, k, d, h, maxb, seed):
        self.k, self.d, self.h = k, d, h
        self.L = L = layout(k, d, h)
        self.slots, self.in1, self.maxb = L["slots"], L["in1"], maxb
        rng = np.random.default_rng(seed)
        p = np.zeros(L["total"], np.float32)
        p[L["emb"]:L["w1"]] = 0.5 * rng.uniform(-1, 1, L["w1"] - L["emb"])

        def fill(off, n, fan_in, gain):
            a = gain * math.sqrt(6.0 / fan_in)
            p[off:off + n] = a * rng.uniform(-1, 1, n)

        fill(L["w1"], h * self.in1, self.in1, 1.0)
        fill(L["w2"], h * h, h, 1.0)
        fill(L["wo"], 256 * h, h, 0.5)
        self.P = cuda.to_device(p)
        self.G = cuda.device_array_like(self.P)
        self.M1 = cuda.to_device(np.zeros_like(p))
        self.V1 = cuda.to_device(np.zeros_like(p))
        sb = np.zeros(self.slots, np.int32)
        for s in range(self.slots):
            if s < k:
                sb[s] = L["emb"]
            elif s < k + NP:
                sb[s] = L["pemb"] + (s - k) * VOCAB * d
            else:
                sb[s] = L["bemb"] + (s - k - NP) * NB * d
        self.slot_base = cuda.to_device(sb)
        B = maxb
        f = lambda *shape: cuda.device_array(shape, np.float32)
        self.X, self.Z1, self.H1, self.Z2, self.H2, self.LG = f(B, self.in1), f(B, h), f(B, h), f(B, h), f(B, h), f(B, 256)
        self.DLG, self.D2, self.D1, self.DX = f(B, 256), f(B, h), f(B, h), f(B, self.in1)
        self.loss = cuda.to_device(np.zeros(1, np.float32))
        self.t = 0

    def view(self, arr, name, shape):
        o = self.L[name]
        n = int(np.prod(shape))
        return arr[o:o + n].reshape(shape)

    def forward(self, tok, B):
        L, h, in1, slots, d, k = self.L, self.h, self.in1, self.slots, self.d, self.k
        P = self.P
        k_gather[grid1(B * slots * d)](P, tok, self.slot_base, self.X, B, slots, d)
        W1, W2, Wo = self.view(P, "w1", (h, in1)), self.view(P, "w2", (h, h)), self.view(P, "wo", (256, h))
        b1, b2, bo = P[L["b1"]:L["b1"] + h], P[L["b2"]:L["b2"] + h], P[L["bo"]:L["bo"] + 256]
        X, Z1, H1, Z2, H2, LG = self.X, self.Z1, self.H1, self.Z2, self.H2, self.LG
        g, b_ = grid2(B, h)
        gemm_nt[g, b_](X, W1, Z1, b1, B, h, in1, True)
        k_relu[grid1(B * h)](Z1.reshape(-1), H1.reshape(-1), B * h)
        gemm_nt[g, b_](H1, W2, Z2, b2, B, h, h, True)
        k_relu[grid1(B * h)](Z2.reshape(-1), H2.reshape(-1), B * h)
        g3, b3 = grid2(B, 256)
        gemm_nt[g3, b3](H2, Wo, LG, bo, B, 256, h, True)
        k_logit_bias[grid1(B * NP)](P, tok, LG, L["wb"], B, k)

    def step(self, tok, target, lr):
        L, h, in1, slots, d, k = self.L, self.h, self.in1, self.slots, self.d, self.k
        B = tok.shape[0]
        P, G = self.P, self.G
        self.forward(tok, B)
        k_zero[grid1(L["total"])](G, L["total"])
        k_softmax_xent[B, 256](self.LG, target, self.DLG, self.loss, B)
        k_wb_grad[grid1(B * NP)](G, tok, self.DLG, L["wb"], B, k)
        k_colsum[grid1(256)](self.DLG, G, L["bo"], B, 256)
        gWo = self.view(G, "wo", (256, h))
        g, b_ = grid2(256, h)
        gemm_tn[g, b_](self.DLG, self.H2, gWo, 256, h, B)  # dlg^T h2
        Wo, W2, W1 = self.view(P, "wo", (256, h)), self.view(P, "w2", (h, h)), self.view(P, "w1", (h, in1))
        g, b_ = grid2(B, h)
        gemm_nn[g, b_](self.DLG, Wo, self.D2, B, h, 256)
        k_relu_bwd[grid1(B * h)](self.D2.reshape(-1), self.Z2.reshape(-1), B * h)
        k_colsum[grid1(h)](self.D2, G, L["b2"], B, h)
        g2, b2_ = grid2(h, h)
        gemm_tn[g2, b2_](self.D2, self.H1, self.view(G, "w2", (h, h)), h, h, B)
        gemm_nn[g, b_](self.D2, W2, self.D1, B, h, h)
        k_relu_bwd[grid1(B * h)](self.D1.reshape(-1), self.Z1.reshape(-1), B * h)
        k_colsum[grid1(h)](self.D1, G, L["b1"], B, h)
        g1, b1_ = grid2(h, in1)
        gemm_tn[g1, b1_](self.D1, self.X, self.view(G, "w1", (h, in1)), h, in1, B)
        gx, bx = grid2(B, in1)
        gemm_nn[gx, bx](self.D1, W1, self.DX, B, in1, h)
        k_scatter[grid1(B * slots * d)](G, tok, self.slot_base, self.DX, B, slots, d)
        self.t += 1
        k_adam[grid1(L["total"])](P, G, self.M1, self.V1, L["total"], np.float32(lr),
                                  np.float32(1 - 0.9 ** self.t), np.float32(1 - 0.999 ** self.t))

    def save(self, path):
        with open(path, "wb") as f:
            f.write(b"NCB2" + struct.pack("<III", self.k, self.d, self.h))
            f.write(self.P.copy_to_host().astype("<f4").tobytes())

    # full training state, so that a run can be stopped (the PC shut down) and continued
    def save_state(self, path, step):
        tmp = path + ".tmp.npz"
        np.savez(tmp, p=self.P.copy_to_host(), m=self.M1.copy_to_host(), v=self.V1.copy_to_host(), t=self.t, step=step)
        os.replace(tmp, path)

    def load_state(self, path):
        with np.load(path) as z:
            self.P.copy_to_device(z["p"]); self.M1.copy_to_device(z["m"]); self.V1.copy_to_device(z["v"])
            self.t = int(z["t"])
            return int(z["step"])


class Corpus:
    def __init__(self, prefix, k, nopred=False):
        self.k = k
        self.nopred = nopred
        self.bytes = np.fromfile(prefix + ".bytes", np.uint8)
        self.feats = np.fromfile(prefix + ".feats", np.uint16).reshape(-1, NP)
        self.starts = np.fromfile(prefix + ".docs", np.uint64)[:-1].astype(np.int64)
        self.n = len(self.bytes)
        assert len(self.feats) == self.n

    def batch(self, idx):
        k = self.k
        ds = self.starts[np.searchsorted(self.starts, idx, side="right") - 1]
        tok = np.empty((len(idx), k + 2 * NP), np.int32)
        for i in range(k):
            pos = idx - 1 - i
            tok[:, i] = np.where(pos >= ds, self.bytes[np.maximum(pos, 0)], 256)
        f = self.feats[idx].astype(np.int32)
        tok[:, k:k + NP] = f & 0x1FF
        tok[:, k + NP:] = f >> 9
        if self.nopred:  # ablation: the network sees no adaptive-predictor information at all
            tok[:, k:k + NP] = NONE
            tok[:, k + NP:] = 0
        return tok, self.bytes[idx].astype(np.int32)


def evaluate(net, c, bs=2048):
    total = 0.0
    for s in range(0, c.n, bs):
        idx = np.arange(s, min(s + bs, c.n))
        tok, tg = c.batch(idx)
        net.forward(cuda.to_device(tok), len(idx))
        net.loss.copy_to_device(np.zeros(1, np.float32))
        k_softmax_xent[len(idx), 256](net.LG, cuda.to_device(tg), net.DLG, net.loss, len(idx))
        total += float(net.loss.copy_to_host()[0])
    return total / c.n / math.log(2)


def gradcheck(net, c, rng):
    idx = np.sort(rng.integers(0, c.n, 64))
    tok, tg = c.batch(idx)
    dtok, dtg = cuda.to_device(tok), cuda.to_device(tg)

    def loss_at():
        net.forward(dtok, 64)
        net.loss.copy_to_device(np.zeros(1, np.float32))
        k_softmax_xent[64, 256](net.LG, dtg, net.DLG, net.loss, 64)
        return float(net.loss.copy_to_host()[0]) / 64

    net.forward(dtok, 64)
    P0 = net.P.copy_to_host()
    lr_save = net.t
    # analytic gradient: run a step with lr = 0 (Adam with lr 0 leaves P unchanged) and read G
    net.step(dtok, dtg, 0.0)
    G = net.G.copy_to_host()
    L = net.L
    rows = {"emb": L["emb"], "pemb": L["pemb"], "w1": L["w1"], "b1": L["b1"], "w2": L["w2"], "b2": L["b2"], "wo": L["wo"], "bo": L["bo"], "wb": L["wb"]}
    ok = True
    for name, off in rows.items():
        # pick parameters with the largest analytic gradient in this tensor
        end = {"emb": L["pemb"], "pemb": L["bemb"], "w1": L["b1"], "b1": L["w2"], "w2": L["b2"], "b2": L["wo"], "wo": L["bo"], "bo": L["wb"], "wb": L["total"]}[name]
        seg = np.abs(G[off:end])
        for j in np.argsort(-seg)[:3]:
            i = off + int(j)
            eps = 1e-2
            for sgn in (+1, -1):
                P = P0.copy()
                P[i] += sgn * eps
                net.P.copy_to_device(P)
                if sgn > 0:
                    lp = loss_at()
                else:
                    lm = loss_at()
            net.P.copy_to_device(P0)
            num = (lp - lm) / (2 * eps)
            rel = abs(num - G[i]) / max(abs(G[i]), 1e-6)
            flag = "ok" if rel < 0.05 else "MISMATCH"
            ok &= rel < 0.05
            print(f"  gradcheck {name:5s}[{int(j)}] analytic {G[i]:+.5f} numeric {num:+.5f} {flag}")
    print("gradcheck", "PASSED" if ok else "FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--h", type=int, default=384)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--gradcheck", action="store_true")
    ap.add_argument("--no-pred", action="store_true", help="ablation: hide the adaptive predictors from the network")
    ap.add_argument("--frac", type=float, default=1.0, help="ablation: train on a random fraction of the training documents")
    ap.add_argument("--ckpt-every", type=float, default=300.0, help="seconds between checkpoints (<out>.ckpt.npz); an existing one is resumed")
    a = ap.parse_args()
    t0 = time.time()
    tr = Corpus(a.train, a.k, a.no_pred)
    va = Corpus(a.val, a.k, a.no_pred) if a.val else None
    print(f"corpus {tr.n:,} bytes, {len(tr.starts)} docs, loaded in {time.time() - t0:.0f}s", flush=True)
    net = Net(a.k, a.d, a.h, max(a.batch, 2048), a.seed)
    print(f"{net.L['total']:,} parameters", flush=True)
    rng = np.random.default_rng(a.seed ^ 0x9E3779B9)
    if a.gradcheck:
        gradcheck(net, tr, rng)
        return

    q = queue.Queue(maxsize=8)
    ckpt = a.out + ".ckpt.npz"
    step0 = net.load_state(ckpt) if os.path.exists(ckpt) else 0
    if step0:
        print(f"resumed at step {step0}", flush=True)

    allowed = None
    if a.frac < 1.0:  # positions of a random subset of whole documents
        r0 = np.random.default_rng(a.seed + 7)
        ends = np.append(tr.starts[1:], tr.n)
        keep = r0.random(len(tr.starts)) < a.frac
        allowed = np.concatenate([np.arange(s0, e0) for s0, e0, kp in zip(tr.starts, ends, keep) if kp])
        print(f"training on {keep.sum()} of {len(keep)} documents, {len(allowed):,} bytes", flush=True)

    def producer():
        r = np.random.default_rng(a.seed + 1 + step0)
        for _ in range(step0, a.steps):
            idx = np.sort(r.integers(0, tr.n, a.batch)) if allowed is None else np.sort(allowed[r.integers(0, len(allowed), a.batch)])
            q.put(tr.batch(idx))

    threading.Thread(target=producer, daemon=True).start()
    t0 = time.time()
    acc = 0.0
    last_ckpt = time.time()
    n_acc = 0
    for step in range(step0, a.steps):
        tok, tg = q.get()
        lr = a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        net.step(cuda.to_device(tok), cuda.to_device(tg), lr)
        n_acc += 1
        if time.time() - last_ckpt > a.ckpt_every and step + 1 != a.steps:
            net.save_state(ckpt, step + 1)
            last_ckpt = time.time()
        if (step + 1) % 100 == 0 or step + 1 == a.steps:
            ls = float(net.loss.copy_to_host()[0])
            net.loss.copy_to_device(np.zeros(1, np.float32))
            n, n_acc = n_acc, 0
            print(f"step {step + 1:>6}/{a.steps}  {ls / (n * a.batch) / math.log(2):.3f} bits/byte  {time.time() - t0:.0f}s", flush=True)
        if va and a.eval_every and (step + 1) % a.eval_every == 0 and step + 1 != a.steps:
            print(f"  validation {evaluate(net, va):.4f} bits/byte after {step + 1} steps", flush=True)
            net.save(a.out)
    net.save(a.out)
    net.save_state(ckpt, a.steps)
    if va:
        print(f"final validation {evaluate(net, va):.4f} bits/byte", flush=True)
    print("saved", a.out)


if __name__ == "__main__":
    main()
