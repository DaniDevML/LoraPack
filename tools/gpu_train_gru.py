#!/usr/bin/env python3
"""GPU (CUDA, via Numba) trainer for a GRU base model.

The recurrent counterpart of tools/gpu_train.py. Same data (the exported predictor features of `lorapack export-feats`),
same loss and the same 13 adaptive history predictors as inputs, but the 12 context bytes of the MLP are replaced by the
recurrent state: at every byte the GRU sees the previous byte and, for each predictor, its proposed byte and confidence bucket.

    h_t = GRU(h_{t-1}, [E_prev[x_{t-1}], E_p[m][pred_m], E_b[m][bucket_m]  for m in 0..13])
    logits_t = Wo h_t + bo (+ wb[m][bucket_m] on each predictor's proposed byte)

Training is stateful truncated back-propagation through time: B streams read documents sequentially, the hidden state is carried
across chunks of T bytes and reset at the start of every document, as when coding a file. Coding itself is done by the CPU
(src/gru.rs); the saved NCG1 file is what the Rust code loads.

    python tools/gpu_train_gru.py --train gpu/train --val gpu/val --out gru.ncg --h 432 --steps 6000
    python tools/gpu_train_gru.py --train gpu/val --out x.ncg --h 24 --gradcheck
"""
import argparse, math, queue, struct, sys, threading, time, os
import numpy as np
from numba import cuda, float32

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_train import gemm_nt, gemm_nn, gemm_tn, k_zero, k_adam, k_colsum, grid1, grid2, NP, NB, VOCAB, NONE  # noqa: E402

DE, DP = 32, 16
PAD = 256


def layout(h):
    L, o = {}, 0
    for name, n in (("emb", VOCAB * DE), ("pemb", NP * VOCAB * DP), ("bemb", NP * NB * DP), ("wx", 3 * h * (DE + 2 * NP * DP)),
                    ("bx", 3 * h), ("wh", 3 * h * h), ("bhn", h), ("wo", 256 * h), ("bo", 256), ("wb", NP * NB)):
        L[name] = o
        o += n
    L["total"], L["in"] = o, DE + 2 * NP * DP
    return L


# ------------------------------------------------------------------------------------------------ kernels
@cuda.jit
def k_build_x(P, prev, tk, bk, X, rows, emb, pemb, bemb):
    i = cuda.grid(1)
    IN = 32 + 2 * 13 * 16
    if i < rows * IN:
        r = i // IN
        j = i % IN
        if j < 32:
            X[r, j] = P[emb + prev[r] * 32 + j]
        else:
            q = j - 32
            if q < 13 * 16:
                m = q // 16
                X[r, j] = P[pemb + (m * 257 + tk[r, m]) * 16 + q % 16]
            else:
                q -= 13 * 16
                m = q // 16
                X[r, j] = P[bemb + (m * 24 + bk[r, m]) * 16 + q % 16]


@cuda.jit
def k_scatter_x(G, prev, tk, bk, DX, rows, emb, pemb, bemb):
    i = cuda.grid(1)
    IN = 32 + 2 * 13 * 16
    if i < rows * IN:
        r = i // IN
        j = i % IN
        v = DX[r, j]
        if j < 32:
            cuda.atomic.add(G, emb + prev[r] * 32 + j, v)
        else:
            q = j - 32
            if q < 13 * 16:
                m = q // 16
                cuda.atomic.add(G, pemb + (m * 257 + tk[r, m]) * 16 + q % 16, v)
            else:
                q -= 13 * 16
                m = q // 16
                cuda.atomic.add(G, bemb + (m * 24 + bk[r, m]) * 16 + q % 16, v)


@cuda.jit
def k_carry(Hall, reset, B, H):  # Hall[0] = 0 for streams that start a document, else the previous chunk's last state
    i = cuda.grid(1)
    if i < B * H:
        b = i // H
        j = i % H
        Hall[0, b, j] = 0.0 if reset[b] != 0 else Hall[Hall.shape[0] - 1, b, j]


@cuda.jit
def k_gates_fwd(GI, GH, Hall, R, Z, N, GHN, bhn, t, B, H):
    i = cuda.grid(1)
    if i < B * H:
        b = i // H
        j = i % H
        row = (t * B + b) * 3 * H
        gr = GI[row + j] + GH[b, j]
        gz = GI[row + H + j] + GH[b, H + j]
        r = 1.0 / (1.0 + math.exp(-gr))
        z = 1.0 / (1.0 + math.exp(-gz))
        ghn = GH[b, 2 * H + j] + bhn[j]
        n = math.tanh(GI[row + 2 * H + j] + r * ghn)
        hp = Hall[t, b, j]
        R[t, b, j] = r
        Z[t, b, j] = z
        N[t, b, j] = n
        GHN[t, b, j] = ghn
        Hall[t + 1, b, j] = (1.0 - z) * n + z * hp


@cuda.jit
def k_gates_bwd(DH, CARRY, R, Z, N, GHN, Hall, dGI, dGH, DHD, gbhn, t, B, H):
    i = cuda.grid(1)
    if i < B * H:
        b = i // H
        j = i % H
        dh = DH[t * B + b, j] + CARRY[b, j]
        r = R[t, b, j]
        z = Z[t, b, j]
        n = N[t, b, j]
        hp = Hall[t, b, j]
        dn = dh * (1.0 - z)
        dz = dh * (hp - n)
        dnp = dn * (1.0 - n * n)
        dr = dnp * GHN[t, b, j]
        drp = dr * r * (1.0 - r)
        dzp = dz * z * (1.0 - z)
        row = t * B + b
        dGI[row, j] = drp
        dGI[row, H + j] = dzp
        dGI[row, 2 * H + j] = dnp
        dGH[row, j] = drp
        dGH[row, H + j] = dzp
        dGH[row, 2 * H + j] = dnp * r
        DHD[b, j] = dh * z
        cuda.atomic.add(gbhn, j, dnp * r)


@cuda.jit
def k_add2(A, Bm, C, n):  # C = A + B (flat)
    i = cuda.grid(1)
    if i < n:
        C[i] = A[i] + Bm[i]


@cuda.jit
def k_add_bias_rows(M, bias, rows, cols):  # M[r, c] += bias[c]
    i = cuda.grid(1)
    if i < rows * cols:
        M[i // cols, i % cols] += bias[i % cols]


@cuda.jit
def k_logit_bias2(P, tk, bk, LG, valid, wb_off, rows):
    i = cuda.grid(1)
    if i < rows * 13:
        r = i // 13
        m = i % 13
        if valid[r] != 0:
            e = tk[r, m]
            if e != 256:
                cuda.atomic.add(LG, (r, e), P[wb_off + m * 24 + bk[r, m]])


@cuda.jit
def k_xent(LG, target, valid, DLG, loss, nvalid):  # one block (256 threads) per row; DLG = (p - onehot) / nvalid, 0 if invalid
    r = cuda.blockIdx.x
    t = cuda.threadIdx.x
    sh = cuda.shared.array(256, float32)
    if valid[r] == 0:
        DLG[r, t] = 0.0
        return
    v = LG[r, t]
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
    p = e / sh[0]
    if t == target[r]:
        cuda.atomic.add(loss, 0, -math.log(p if p > 1e-30 else 1e-30))
        DLG[r, t] = (p - 1.0) / nvalid
    else:
        DLG[r, t] = p / nvalid


@cuda.jit
def k_wb_grad2(G, tk, bk, DLG, valid, wb_off, rows):
    i = cuda.grid(1)
    if i < rows * 13:
        r = i // 13
        m = i % 13
        if valid[r] != 0:
            e = tk[r, m]
            if e != 256:
                cuda.atomic.add(G, wb_off + m * 24 + bk[r, m], DLG[r, e])


@cuda.jit
def k_sumsq(G, n, out):
    i = cuda.grid(1)
    v = float32(0.0)
    if i < n:
        v = G[i] * G[i]
    sh = cuda.shared.array(256, float32)
    t = cuda.threadIdx.x
    sh[t] = v
    cuda.syncthreads()
    s = 128
    while s > 0:
        if t < s:
            sh[t] += sh[t + s]
        cuda.syncthreads()
        s //= 2
    if t == 0:
        cuda.atomic.add(out, 0, sh[0])


@cuda.jit
def k_scale(G, n, s):
    i = cuda.grid(1)
    if i < n:
        G[i] *= s


class Net:
    def __init__(self, h, B, T, seed):
        self.h, self.B, self.T = h, B, T
        self.L = L = layout(h)
        rng = np.random.default_rng(seed)
        p = np.zeros(L["total"], np.float32)
        p[L["emb"]:L["wx"]] = 0.5 * rng.uniform(-1, 1, L["wx"] - L["emb"])
        k = 1.0 / math.sqrt(h)
        p[L["wx"]:L["wx"] + 3 * h * L["in"]] = rng.uniform(-k, k, 3 * h * L["in"])
        p[L["wh"]:L["wh"] + 3 * h * h] = rng.uniform(-k, k, 3 * h * h)
        a = 0.5 * math.sqrt(6.0 / h)
        p[L["wo"]:L["wo"] + 256 * h] = rng.uniform(-a, a, 256 * h)
        self.P = cuda.to_device(p)
        self.G = cuda.device_array_like(self.P)
        self.M1 = cuda.to_device(np.zeros_like(p))
        self.V1 = cuda.to_device(np.zeros_like(p))
        self.t = 0
        f = lambda *s: cuda.device_array(s, np.float32)
        rows = B * T
        IN = L["in"]
        self.X, self.GI, self.GH = f(rows, IN), f(rows * 3 * h), f(B, 3 * h)
        self.Hall = f(T + 1, B, h)
        self.R, self.Z, self.N, self.GHN = f(T, B, h), f(T, B, h), f(T, B, h), f(T, B, h)
        self.LG, self.DLG = f(rows, 256), f(rows, 256)
        self.DH = f(rows, h)
        self.dGI, self.dGH = f(rows, 3 * h), f(rows, 3 * h)
        self.DHD, self.CARRY, self.TMP = f(B, h), f(B, h), f(B, h)
        self.dX = f(rows, IN)
        self.gbhn = cuda.to_device(np.zeros(h, np.float32))
        self.loss = cuda.to_device(np.zeros(1, np.float32))
        self.sumsq = cuda.to_device(np.zeros(1, np.float32))
        self.Hall.copy_to_device(np.zeros((T + 1, B, h), np.float32))

    def view(self, arr, name, shape):
        o = self.L[name]
        return arr[o:o + int(np.prod(shape))].reshape(shape)

    def forward(self, bt, with_loss=True):
        """bt: dict of device arrays prev[rows], tk[rows,13], bk[rows,13], target[rows], valid[rows], reset[B]."""
        L, h, B, T = self.L, self.h, self.B, self.T
        rows, IN, P = B * T, L["in"], self.P
        k_carry[grid1(B * h)](self.Hall, bt["reset"], B, h)
        k_build_x[grid1(rows * IN)](P, bt["prev"], bt["tk"], bt["bk"], self.X, rows, L["emb"], L["pemb"], L["bemb"])
        Wx, Wh, Wo = self.view(P, "wx", (3 * h, IN)), self.view(P, "wh", (3 * h, h)), self.view(P, "wo", (256, h))
        GI2 = self.GI.reshape(rows, 3 * h)
        g, b_ = grid2(rows, 3 * h)
        gemm_nt[g, b_](self.X, Wx, GI2, P[L["bx"]:L["bx"] + 3 * h], rows, 3 * h, IN, True)
        gB, bB = grid2(B, 3 * h)
        bhn = P[L["bhn"]:L["bhn"] + h]
        for t in range(T):
            gemm_nt[gB, bB](self.Hall[t], Wh, self.GH, bhn, B, 3 * h, h, False)
            k_gates_fwd[grid1(B * h)](self.GI, self.GH, self.Hall, self.R, self.Z, self.N, self.GHN, bhn, t, B, h)
        Hout = self.Hall.reshape((T + 1) * B, h)[B:]
        gL, bL = grid2(rows, 256)
        gemm_nt[gL, bL](Hout, Wo, self.LG, P[L["bo"]:L["bo"] + 256], rows, 256, h, True)
        k_logit_bias2[grid1(rows * 13)](P, bt["tk"], bt["bk"], self.LG, bt["valid"], L["wb"], rows)
        self.loss.copy_to_device(np.zeros(1, np.float32))
        k_xent[rows, 256](self.LG, bt["target"], bt["valid"], self.DLG, self.loss, np.float32(max(bt["nvalid"], 1)))

    def backward(self, bt):
        L, h, B, T = self.L, self.h, self.B, self.T
        rows, IN, P, G = B * T, L["in"], self.P, self.G
        k_zero[grid1(L["total"])](G, L["total"])
        Wx, Wh, Wo = self.view(P, "wx", (3 * h, IN)), self.view(P, "wh", (3 * h, h)), self.view(P, "wo", (256, h))
        Hout = self.Hall.reshape((T + 1) * B, h)[B:]
        Hprev = self.Hall.reshape((T + 1) * B, h)[:rows]
        k_wb_grad2[grid1(rows * 13)](G, bt["tk"], bt["bk"], self.DLG, bt["valid"], L["wb"], rows)
        k_colsum[grid1(256)](self.DLG, G, L["bo"], rows, 256)
        g, b_ = grid2(256, h)
        gemm_tn[g, b_](self.DLG, Hout, self.view(G, "wo", (256, h)), 256, h, rows)
        gD, bD = grid2(rows, h)
        gemm_nn[gD, bD](self.DLG, Wo, self.DH, rows, h, 256)
        self.CARRY.copy_to_device(np.zeros((B, h), np.float32))
        self.gbhn.copy_to_device(np.zeros(h, np.float32))
        gT, bT = grid2(B, h)
        for t in range(T - 1, -1, -1):
            k_gates_bwd[grid1(B * h)](self.DH, self.CARRY, self.R, self.Z, self.N, self.GHN, self.Hall, self.dGI, self.dGH, self.DHD, self.gbhn, t, B, h)
            gemm_nn[gT, bT](self.dGH[t * B:(t + 1) * B], Wh, self.TMP, B, h, 3 * h)
            k_add2[grid1(B * h)](self.TMP.reshape(-1), self.DHD.reshape(-1), self.CARRY.reshape(-1), B * h)
        g3, b3 = grid2(3 * h, h)
        gemm_tn[g3, b3](self.dGH, Hprev, self.view(G, "wh", (3 * h, h)), 3 * h, h, rows)
        G[L["bhn"]:L["bhn"] + h].copy_to_device(self.gbhn)
        gx, bx_ = grid2(3 * h, IN)
        gemm_tn[gx, bx_](self.dGI, self.X, self.view(G, "wx", (3 * h, IN)), 3 * h, IN, rows)
        k_colsum[grid1(3 * h)](self.dGI, G, L["bx"], rows, 3 * h)
        gX, bX = grid2(rows, IN)
        gemm_nn[gX, bX](self.dGI, Wx, self.dX, rows, IN, 3 * h)
        k_scatter_x[grid1(rows * IN)](G, bt["prev"], bt["tk"], bt["bk"], self.dX, rows, L["emb"], L["pemb"], L["bemb"])

    def step(self, bt, lr, clip=1.0):
        self.forward(bt)
        self.backward(bt)
        n = self.L["total"]
        self.sumsq.copy_to_device(np.zeros(1, np.float32))
        k_sumsq[(n + 255) // 256, 256](self.G, n, self.sumsq)
        norm = math.sqrt(float(self.sumsq.copy_to_host()[0]))
        if clip > 0 and norm > clip:
            k_scale[grid1(n)](self.G, n, np.float32(clip / (norm + 1e-6)))
        self.t += 1
        k_adam[grid1(n)](self.P, self.G, self.M1, self.V1, n, np.float32(lr), np.float32(1 - 0.9 ** self.t), np.float32(1 - 0.999 ** self.t))
        return norm

    def save(self, path):
        with open(path, "wb") as f:
            f.write(b"NCG1" + struct.pack("<III", self.h, DE, DP))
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

    def load_params(self, path):
        raw = open(path, "rb").read()
        assert raw[:4] == b"NCG1"
        self.P.copy_to_device(np.frombuffer(raw[16:], "<f4").copy())


class Corpus:
    def __init__(self, prefix, limit_docs=None):
        self.bytes = np.fromfile(prefix + ".bytes", np.uint8)
        self.feats = np.fromfile(prefix + ".feats", np.uint16).reshape(-1, NP)
        st = np.fromfile(prefix + ".docs", np.uint64).astype(np.int64)
        self.starts, self.n = st[:-1], len(self.bytes)
        self.lens = np.diff(st)
        assert len(self.feats) == self.n

    def chunk(self, doc, pos, T):
        """Rows for T consecutive bytes of `doc` from `pos` (time-major handled by the caller); returns (idx, prev, valid)."""
        s, ln = self.starts[doc], self.lens[doc]
        t = np.arange(T)
        valid = (pos + t) < ln
        idx = np.where(valid, s + pos + t, s)
        prev = np.where(valid & (pos + t > 0), self.bytes[np.maximum(idx - 1, 0)], PAD)
        return idx, prev.astype(np.int32), valid


def make_batch(c, docs, pos, T, rng_pick, B):
    """One chunk for each of the B streams. docs/pos are updated in place; returns host arrays (time-major rows) and nvalid."""
    reset = np.zeros(B, np.int32)
    idx = np.zeros((T, B), np.int64)
    prev = np.zeros((T, B), np.int32)
    valid = np.zeros((T, B), np.int32)
    for b in range(B):
        if docs[b] < 0 or pos[b] >= c.lens[docs[b]]:
            docs[b] = rng_pick()
            pos[b] = 0
            reset[b] = 1
        i, pv, v = c.chunk(docs[b], pos[b], T)
        idx[:, b], prev[:, b], valid[:, b] = i, pv, v
        pos[b] += T
    f = c.feats[idx.reshape(-1)].astype(np.int32)
    return {"prev": prev.reshape(-1), "tk": np.ascontiguousarray(f & 0x1FF), "bk": np.ascontiguousarray(f >> 9),
            "target": c.bytes[idx.reshape(-1)].astype(np.int32), "valid": valid.reshape(-1), "reset": reset,
            "nvalid": int(valid.sum())}


def to_dev(hb):
    d = {k: (cuda.to_device(v) if isinstance(v, np.ndarray) else v) for k, v in hb.items()}
    return d


def evaluate(net, c, doc_ids, max_len=None):
    """Mean bits per byte over the given documents (each processed from its start, state reset), in batches of net.B streams."""
    B, T = net.B, net.T
    tot, cnt = 0.0, 0
    order = sorted(doc_ids, key=lambda d: -min(c.lens[d], max_len or 1 << 60))
    for s in range(0, len(order), B):
        grp = order[s:s + B]
        docs = np.full(B, -1, np.int64)
        docs[:len(grp)] = grp
        pos = np.zeros(B, np.int64)
        lim = np.zeros(B, np.int64)
        lim[:len(grp)] = [min(c.lens[d], max_len or 1 << 60) for d in grp]
        steps = int(math.ceil(lim.max() / T))
        for k in range(steps):
            reset = np.full(B, 1 if k == 0 else 0, np.int32)
            idx = np.zeros((T, B), np.int64); prev = np.zeros((T, B), np.int32); valid = np.zeros((T, B), np.int32)
            for b in range(len(grp)):
                ii, pv, v = c.chunk(docs[b], pos[b], T)
                v = v & ((pos[b] + np.arange(T)) < lim[b])
                idx[:, b], prev[:, b], valid[:, b] = ii, pv, v
                pos[b] += T
            f = c.feats[idx.reshape(-1)].astype(np.int32)
            hb = {"prev": prev.reshape(-1), "tk": np.ascontiguousarray(f & 0x1FF), "bk": np.ascontiguousarray(f >> 9),
                  "target": c.bytes[idx.reshape(-1)].astype(np.int32), "valid": valid.reshape(-1), "reset": reset, "nvalid": int(valid.sum())}
            net.forward(to_dev(hb))
            tot += float(net.loss.copy_to_host()[0])
            cnt += hb["nvalid"]
    return tot / max(cnt, 1) / math.log(2)


def gradcheck(net, c, rng):
    B, T = net.B, net.T
    docs = np.full(B, -1, np.int64); pos = np.zeros(B, np.int64)
    pick = lambda: int(rng.integers(0, len(c.starts)))
    hb = make_batch(c, docs, pos, T, pick, B)
    bt = to_dev(hb)

    def loss_at():
        net.forward(bt)
        return float(net.loss.copy_to_host()[0]) / hb["nvalid"]

    net.forward(bt); net.backward(bt)
    G = net.G.copy_to_host(); P0 = net.P.copy_to_host(); L = net.L
    ends = {"emb": L["pemb"], "pemb": L["bemb"], "bemb": L["wx"], "wx": L["bx"], "bx": L["wh"], "wh": L["bhn"], "bhn": L["wo"], "wo": L["bo"], "bo": L["wb"], "wb": L["total"]}
    ok = True
    for name, end in ends.items():
        off = L[name]
        for j in np.argsort(-np.abs(G[off:end]))[:3]:
            i = off + int(j); eps = 3e-3; vals = []
            for sg in (1, -1):
                P = P0.copy(); P[i] += sg * eps; net.P.copy_to_device(P); vals.append(loss_at())
            net.P.copy_to_device(P0)
            num = (vals[0] - vals[1]) / (2 * eps)
            rel = abs(num - G[i]) / max(abs(G[i]), 1e-6)
            ok &= rel < 0.05
            print(f"  gradcheck {name:5s}[{int(j)}] analytic {G[i]:+.5f} numeric {num:+.5f} {'ok' if rel < 0.05 else 'MISMATCH'}")
    print("gradcheck", "PASSED" if ok else "FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val"); ap.add_argument("--out", required=True)
    ap.add_argument("--h", type=int, default=432); ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--gradcheck", action="store_true"); ap.add_argument("--init"); ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=float, default=300.0, help="seconds between checkpoints (<out>.ckpt.npz); an existing one is resumed")
    a = ap.parse_args()
    t0 = time.time()
    tr = Corpus(a.train)
    va = Corpus(a.val) if a.val else None
    print(f"corpus {tr.n:,} bytes, {len(tr.starts)} docs, loaded in {time.time() - t0:.0f}s", flush=True)
    net = Net(a.h, a.batch, a.T, a.seed)
    if a.init:
        net.load_params(a.init)
    print(f"{net.L['total']:,} parameters (H={a.h})", flush=True)
    rng = np.random.default_rng(a.seed ^ 0x51ED)
    if a.gradcheck:
        gradcheck(net, tr, rng)
        return
    cum = np.cumsum(tr.lens)
    val_ids = None
    if va is not None:  # fixed validation subset for the periodic check: all web/python-sized docs and 200 KB of every large one
        val_ids = list(range(len(va.starts)))
    q = queue.Queue(maxsize=6)
    ckpt = a.out + ".ckpt.npz"
    step0 = net.load_state(ckpt) if os.path.exists(ckpt) else 0
    if step0:
        print(f"resumed at step {step0}", flush=True)

    def producer():
        r = np.random.default_rng(a.seed + 1 + step0)
        docs = np.full(a.batch, -1, np.int64); pos = np.zeros(a.batch, np.int64)
        pick = lambda: int(np.searchsorted(cum, r.integers(0, tr.n), side="right"))  # position-uniform, as for the MLP
        for _ in range(step0, a.steps):
            q.put(make_batch(tr, docs, pos, a.T, pick, a.batch))

    threading.Thread(target=producer, daemon=True).start()
    t0 = time.time(); acc = 0.0; cnt = 0; toks = 0
    last_ckpt = time.time()
    for step in range(step0, a.steps):
        hb = q.get()
        lr = a.lr * min(1.0, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        net.step(to_dev(hb), lr, a.clip)
        acc += float(net.loss.copy_to_host()[0]); cnt += hb["nvalid"]; toks += hb["nvalid"]
        if time.time() - last_ckpt > a.ckpt_every and step + 1 != a.steps:
            net.save_state(ckpt, step + 1)
            last_ckpt = time.time()
        if (step + 1) % 50 == 0:
            print(f"step {step + 1:>6}/{a.steps}  {acc / max(cnt, 1) / math.log(2):.3f} bits/byte  {toks / (time.time() - t0):.0f} tok/s  {time.time() - t0:.0f}s", flush=True)
            acc = 0.0; cnt = 0
        if a.save_every and (step + 1) % a.save_every == 0 and step + 1 != a.steps:
            net.save(a.out)  # checkpoint: nothing is lost if the run is cut short
        if va is not None and a.eval_every and (step + 1) % a.eval_every == 0 and step + 1 != a.steps:
            print(f"  validation {evaluate(net, va, val_ids, max_len=50_000):.4f} bits/byte after {step + 1} steps (enwik8 pieces cut to 50 KB)", flush=True)
            net.save(a.out)
    net.save(a.out)
    net.save_state(ckpt, a.steps)
    if va is not None:
        print(f"final validation {evaluate(net, va, val_ids, max_len=50_000):.4f} bits/byte (enwik8 pieces cut to 50 KB)", flush=True)
    print("saved", a.out)


if __name__ == "__main__":
    main()
