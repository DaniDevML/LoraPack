#!/usr/bin/env python3
"""GPU encoder/decoder for the integer model (branch exp/int8-gpu): bit-exact with the CPU engine in src/q8.rs.

Everything on the device is integer arithmetic written by hand (no cuBLAS, no floating point on the coding path):
  * adaptive history predictors (a port of src/pred.rs), per stream;
  * layer 1 as table lookups, int8 x int8 -> int32 matrix products for layers 2 and 3 (the products are formed in float32 holding
    integers and summed in chunks of 512 terms, where every partial sum is below 2^24 and therefore exact, then accumulated in int32);
  * requantisation by integer multiply-and-shift, logits -> weights by an integer exp table, integer cumulative frequencies;
  * the 64-bit carry-propagating range coder of src/rc.rs.
A file is cut into blocks that are coded independently (own predictors, own range-coder stream), so that many blocks run in parallel as the
rows of the matrix products. The container is the one of src/q8.rs (mode 6), so a file written here decodes with the Rust CPU engine and vice versa.

    python tools/q8_gpu.py compress in.bin out.ncz --model m.q8 --blocks 64
    python tools/q8_gpu.py decompress out.ncz back.bin --model m.q8
"""
import argparse, math, struct, sys, time, zlib
import numpy as np
from numba import cuda, uint8, uint16, uint32, uint64, int32, int64, float32

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from fast_gemm import BK, BM, BN  # noqa: E402

NP, NB, VOCAB, NONE, TOT = 13, 24, 257, 256, 1 << 22
N_ORD = 8
ORDERS = np.array([1, 2, 3, 4, 5, 6, 8, 12], np.int32)
N_CTX = 12
CHUNK_K = 512  # exact float32 accumulation window


# ------------------------------------------------------------------------------------------------ model
class Model:
    def __init__(self, path):
        b = open(path, "rb").read()
        assert b[:4] == b"NCQ1"
        ver, k, d, h, shift, frac, expn, expbits = struct.unpack("<8I", b[4:36])
        assert (ver, shift, frac, expbits) == (1, 30, 5, 24)
        self.k, self.d, self.h, self.expn = k, d, h, expn
        pos = 40
        in1 = (k + 2 * NP) * d

        def take(n, dt):
            nonlocal pos
            a = np.frombuffer(b, dtype=dt, count=n, offset=pos).copy()
            pos += a.nbytes
            return a

        self.emb = take(VOCAB * d, np.int8); self.pemb = take(NP * VOCAB * d, np.int8); self.bemb = take(NP * NB * d, np.int8)
        self.w1 = take(h * in1, np.int8).reshape(h, in1)
        self.m1 = take(h, "<i4"); self.b1 = take(h, "<i4")
        self.w2 = take(h * h, np.int8).reshape(h, h)
        self.m2 = take(h, "<i4"); self.b2 = take(h, "<i4")
        self.wo = take(256 * h, np.int8).reshape(256, h)
        self.mo = take(256, "<i4"); self.bo = take(256, "<i4"); self.wb = take(NP * NB, "<i4")
        self.exp = take(expn, "<u4")
        assert pos == len(b), "model size mismatch"
        # layer-1 tables, exact integer matrix products
        rows = []
        for s in range(k + 2 * NP):
            W = self.w1[:, s * d:(s + 1) * d].astype(np.int32)
            if s < k:
                E = self.emb.reshape(VOCAB, d)
            elif s < k + NP:
                m = s - k
                E = self.pemb.reshape(NP, VOCAB, d)[m]
            else:
                m = s - k - NP
                E = self.bemb.reshape(NP, NB, d)[m]
            rows.append(E.astype(np.int32) @ W.T)
        self.tbl = np.concatenate(rows).astype(np.int32)  # row order: slot-major, as src/q8.rs: (slot, token) -> slot*VOCAB+tok for slot < k+NP
        # src/q8.rs indexes context/predictor slots by s*VOCAB+tok and confidence slots by (k+NP)*VOCAB + m*NB + b: same concatenation order
        # fingerprint as src/q8.rs
        hsh = 0x811C9DC5
        for v in (k, d, h):
            hsh = ((hsh ^ v) * 16777619) & 0xFFFFFFFF
        for a in (self.emb, self.pemb, self.bemb, self.w1, self.w2, self.wo):
            for v in a.reshape(-1).astype(np.uint8).tolist():
                hsh = ((hsh ^ v) * 16777619) & 0xFFFFFFFF
        for a in (self.m1, self.b1, self.m2, self.b2, self.mo, self.bo, self.wb):
            for v in a.astype(np.int64).tolist():
                hsh = ((hsh ^ (v & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
        self.fp = hsh

    def to_device(self):
        d = {}
        d["tbl"] = cuda.to_device(self.tbl)
        d["w2"] = cuda.to_device(self.w2.astype(np.float32)); d["wo"] = cuda.to_device(self.wo.astype(np.float32))
        for n in ("m1", "b1", "m2", "b2", "mo", "bo", "wb", "exp"):
            d[n] = cuda.to_device(getattr(self, n))
        return d


# ------------------------------------------------------------------------------------------------ predictors (port of src/pred.rs)
@cuda.jit(device=True)
def mix32(h):
    h ^= h >> uint32(15)
    h = uint32(h * uint32(0x2C1B3C6D))
    h ^= h >> uint32(12)
    h = uint32(h * uint32(0x297A2D39))
    return h ^ (h >> uint32(15))


@cuda.jit(device=True)
def hash_bytes(hist, s, lo, hi, salt):
    h = uint32(0x811C9DC5) ^ uint32(uint32(salt) * uint32(0x9E3779B1))
    for i in range(lo, hi):
        h = uint32((h ^ uint32(hist[s, i])) * uint32(0x01000193))
    return mix32(h)


@cuda.jit(device=True)
def chk32(h):
    return uint32(uint32(h * uint32(0x9E3779B1)) >> uint32(16)) | uint32(1)


@cuda.jit(device=True)
def len_bucket(l):
    if l == 0:
        return 0
    if l <= 16:
        return l
    if l <= 24:
        return 17
    if l <= 32:
        return 18
    if l <= 48:
        return 19
    if l <= 64:
        return 20
    if l <= 128:
        return 21
    if l <= 256:
        return 22
    return 23


@cuda.jit(device=True)
def is_word(c):
    return (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c == 95 or c >= 128


@cuda.jit(device=True)
def predict_one(hist, s, t, tabs, cur, pi, pw, mask, orders, fout, ft):
    # pi: [ptr, len, line_start, prev_start]; pw: [wh, pwh]
    for m in range(8):
        n = orders[m]
        cur[s, m] = hash_bytes(hist, s, t - n, t, n) if t >= n else uint32(0)
    wh = pw[s, 0]
    pwh = pw[s, 1]
    b1 = uint32(hist[s, t - 1]) if t >= 1 else uint32(0)
    b2 = uint32(hist[s, t - 2]) if t >= 2 else uint32(0)
    b3 = uint32(hist[s, t - 3]) if t >= 3 else uint32(0)
    add = (b1 + uint32(1)) if wh == 0 else uint32(0)
    cur[s, 8] = mix32(uint32(uint32(wh * uint32(31)) + add) ^ uint32(0x1000))
    cur[s, 9] = mix32(uint32(wh * uint32(0x9E3779B1)) ^ uint32(pwh * uint32(0x85EBCA6B)) ^ uint32(0x2000))
    cur[s, 10] = mix32(((b2 << uint32(8)) | b3) ^ uint32(0x30000000))
    col = t - pi[s, 2]
    above = uint32(0)
    if pi[s, 3] + col < pi[s, 2]:
        above = uint32(hist[s, pi[s, 3] + col])
    cur[s, 11] = mix32(((above << uint32(16)) | (b1 << uint32(8)) | uint32(1 if col == 0 else 0)) ^ uint32(0x40000000))
    for m in range(12):
        h = cur[s, m]
        ent = tabs[s, m, h & mask]
        e = uint32(256)
        bk = uint32(0)
        if h != 0 and ent != 0 and (ent >> uint32(16)) == chk32(h):
            e = ent & uint32(0xFF)
            bk = (ent >> uint32(8)) & uint32(0xFF)
            if bk > 15:
                bk = uint32(15)
        fout[s, ft, m] = uint16((bk << uint32(9)) | e)
    if pi[s, 1] > 0:
        fout[s, ft, 12] = uint16((uint32(len_bucket(pi[s, 1])) << uint32(9)) | uint32(hist[s, pi[s, 0]]))
    else:
        fout[s, ft, 12] = uint16(256)


@cuda.jit(device=True)
def update_one(hist, s, t, tabs, mt, cur, pi, pw, mask):
    c = uint32(hist[s, t])
    for m in range(12):
        h = cur[s, m]
        if h == 0:
            continue
        idx = h & mask
        ck = chk32(h)
        ent = tabs[s, m, idx]
        if ent != 0 and (ent >> uint32(16)) == ck and (ent & uint32(0xFF)) == c:
            cnt = ((ent >> uint32(8)) & uint32(0xFF)) + uint32(1)
            if cnt > 255:
                cnt = uint32(255)
            tabs[s, m, idx] = uint32((ck << uint32(16)) | (cnt << uint32(8)) | c)
        else:
            tabs[s, m, idx] = uint32((ck << uint32(16)) | uint32(1 << 8) | c)
    if is_word(c):
        pw[s, 0] = mix32(uint32(uint32(pw[s, 0] + c + uint32(1)) * uint32(0x01000193))) | uint32(1)
    elif pw[s, 0] != 0:
        pw[s, 1] = pw[s, 0]
        pw[s, 0] = uint32(0)
    if c == 10:
        pi[s, 3] = pi[s, 2]
        pi[s, 2] = t + 1
    if pi[s, 1] > 0 and uint32(hist[s, pi[s, 0]]) == c:
        pi[s, 1] += 1
        pi[s, 0] += 1
    else:
        pi[s, 1] = 0
    n = t + 1  # hist.len()
    if n >= 5:
        hh = hash_bytes(hist, s, n - 5, n, 99) & mask
        if pi[s, 1] == 0:
            cand = int64(mt[s, hh])
            if cand > 0:
                l = int64(0)
                while l < 400 and l < cand and hist[s, cand - 1 - l] == hist[s, t - l]:
                    l += 1
                if l >= 5:
                    pi[s, 1] = l
                    pi[s, 0] = cand
        mt[s, hh] = uint32(n)


@cuda.jit
def k_feats(hist, lens, tabs, mt, cur, pi, pw, masks, orders, feats):
    s = cuda.grid(1)
    if s < hist.shape[0]:
        for t in range(lens[s]):
            predict_one(hist, s, t, tabs, cur, pi, pw, masks[s], orders, feats, t)
            update_one(hist, s, t, tabs, mt, cur, pi, pw, masks[s])


# ------------------------------------------------------------------------------------------------ network
@cuda.jit(device=True)
def requant(z, m):
    return (int64(z) * int64(m) + int64(1 << 29)) >> int64(30)


@cuda.jit
def k_layer1(hist, feats, tbl, b1, m1, H1, tpos, fidx, S, H, K):
    """H1[row, o] = clamp(requant(b1 + sum of 38 table rows)) as float32; row = stream index; tpos/fidx: time index in hist / feats rows."""
    i = cuda.grid(1)
    if i < S * H:
        s = i // H
        o = i % H
        t = tpos[s]
        f = fidx[s]
        z = b1[o]
        for si in range(K):
            tok = 256
            if t > si:
                tok = int32(hist[s, t - 1 - si])
            z += tbl[si * 257 + tok, o]
        for m in range(13):
            fe = int32(feats[s, f, m])
            z += tbl[(K + m) * 257 + (fe & 0x1FF), o]
        for m in range(13):
            fe = int32(feats[s, f, m])
            z += tbl[(K + 13) * 257 + m * 24 + (fe >> 9), o]
        v = requant(z, m1[o])
        v = 0 if v < 0 else (127 if v > 127 else v)
        H1[s, o] = float32(v)


@cuda.jit
def k_requant_hidden(Z, bias, mult, Hn, S, H):
    i = cuda.grid(1)
    if i < S * H:
        s = i // H
        o = i % H
        v = requant(Z[s, o] + bias[o], mult[o])
        v = 0 if v < 0 else (127 if v > 127 else v)
        Hn[s, o] = float32(v)


@cuda.jit
def gemm_nt_exact(A, Bm, C, M, N, K):
    """C[M,N] (int32) = A[M,K] . B[N,K]^T with float32 arithmetic on integer values, flushed to int32 every CHUNK_K terms (exact)."""
    As = cuda.shared.array((16, 64), float32)
    Bs = cuda.shared.array((16, 64), float32)
    tid = cuda.threadIdx.x
    tx = tid % 16
    ty = tid // 16
    m0 = cuda.blockIdx.y * 64
    n0 = cuda.blockIdx.x * 64
    acc = cuda.local.array((4, 4), float32)
    tot = cuda.local.array((4, 4), int32)
    for i in range(4):
        for j in range(4):
            acc[i, j] = 0.0
            tot[i, j] = 0
    for k0 in range(0, K, 16):
        for r in range(4):
            e = tid + 256 * r
            i = e // 16
            kk = e % 16
            ga = m0 + i
            gb = n0 + i
            As[kk, i] = A[ga, k0 + kk] if (ga < M and k0 + kk < K) else float32(0.0)
            Bs[kk, i] = Bm[gb, k0 + kk] if (gb < N and k0 + kk < K) else float32(0.0)
        cuda.syncthreads()
        for kk in range(16):
            for i in range(4):
                a = As[kk, ty * 4 + i]
                for j in range(4):
                    acc[i, j] += a * Bs[kk, tx * 4 + j]
        cuda.syncthreads()
        if (k0 + 16) % 512 == 0:
            for i in range(4):
                for j in range(4):
                    tot[i, j] += int32(acc[i, j])
                    acc[i, j] = 0.0
    for i in range(4):
        r = m0 + ty * 4 + i
        for j in range(4):
            c = n0 + tx * 4 + j
            if r < M and c < N:
                C[r, c] = tot[i, j] + int32(acc[i, j])


# ------------------------------------------------------------------------------------------------ probabilities and range coder
@cuda.jit(device=True)
def cum_from_logits(lg, s, feats, f, bo_unused, wb, exp_tab, cum, wtmp):
    mx = lg[s, 0]
    for c in range(256):
        if lg[s, c] > mx:
            mx = lg[s, c]
    tot = uint64(0)
    for c in range(256):
        d = mx - lg[s, c]
        w = uint32(exp_tab[d]) if d < exp_tab.shape[0] else uint32(0)
        wtmp[s, c] = w
        tot += uint64(w)
    cum[s, 0] = uint32(0)
    for c in range(256):
        cum[s, c + 1] = cum[s, c] + uint32(1) + uint32(uint64(wtmp[s, c]) * uint64(TOT - 256) // tot)
    return cum[s, 256]


@cuda.jit
def k_logits(Zo, bo, mo, feats, fidx, wb, lg, S):
    i = cuda.grid(1)
    if i < S * 256:
        s = i // 256
        c = i % 256
        lg[s, c] = int32(requant(Zo[s, c] + bo[c], mo[c]))


@cuda.jit
def k_bias(feats, fidx, wb, lg, S):
    s = cuda.grid(1)
    if s < S:
        f = fidx[s]
        for m in range(13):
            fe = int32(feats[s, f, m])
            e = fe & 0x1FF
            if e != 256:
                lg[s, e] += wb[m * 24 + (fe >> 9)]


@cuda.jit(device=True)
def enc_shift_low(st, s, out, op):
    lo = st[s, 0]
    carry = st[s, 4]
    if lo < uint64(0xFF00000000000000) or carry != 0:
        temp = uint64(st[s, 2])
        while True:
            out[s, op[s]] = uint8((temp + carry) & uint64(0xFF))
            op[s] += 1
            temp = uint64(0xFF)
            st[s, 3] -= uint64(1)
            if st[s, 3] == 0:
                break
        st[s, 2] = lo >> uint64(56)
    st[s, 3] += uint64(1)
    st[s, 0] = (lo & uint64(0x00FFFFFFFFFFFFFF)) << uint64(8)
    st[s, 4] = uint64(0)


@cuda.jit(device=True)
def esc_mix(s, total_in, cum, cum2, cnt, nn, wm):
    """Integer fixed-share mixture of the network and an adaptive order-0 model (port of Escape::mix in src/q8.rs)."""
    w_m = wm[s]
    wq = uint64(65536) - w_m
    ti = uint64(total_in)
    n = nn[s]
    cum2[s, 0] = uint32(0)
    for i in range(256):
        pm = (uint64(cum[s, i + 1] - cum[s, i]) << uint64(24)) // ti
        q = (uint64(cnt[s, i]) << uint64(24)) // n
        p = (w_m * pm + wq * q) >> uint64(16)
        cum2[s, i + 1] = cum2[s, i] + uint32(1) + uint32((p * uint64(TOT - 256)) >> uint64(24))
    return cum2[s, 256]


@cuda.jit(device=True)
def esc_update(s, b, total_in, cum, cnt, nn, wm):
    ti = uint64(total_in)
    pm = (uint64(cum[s, b + 1] - cum[s, b]) << uint64(24)) // ti
    q = (uint64(cnt[s, b]) << uint64(24)) // nn[s]
    a = wm[s] * pm
    c = (uint64(65536) - wm[s]) * q
    w = (a << uint64(16)) // (a + c)
    wm[s] = w - (w >> uint64(10)) + uint64(32)
    cnt[s, b] += uint32(16)
    nn[s] += uint64(16)


@cuda.jit
def k_encode(lg, feats, fidx, wb, exp_tab, syms, tpos, valid, st, out, op, cum, wtmp, cum2, cnt, nn, wm, S):
    """One symbol per stream. st[s] = [low_lo, range, cache, cache_size, carry]."""
    s = cuda.grid(1)
    if s < S and valid[s] != 0:
        total_in = cum_from_logits(lg, s, feats, fidx[s], 0, wb, exp_tab, cum, wtmp)
        total = esc_mix(s, total_in, cum, cum2, cnt, nn, wm)
        b = int64(syms[s])
        cl = uint64(cum2[s, b])
        fr = uint64(cum2[s, b + 1] - cum2[s, b])
        esc_update(s, b, total_in, cum, cnt, nn, wm)
        r = st[s, 1] // uint64(total)
        add = r * cl
        lo = st[s, 0]
        nl = lo + add
        if nl < lo:
            st[s, 4] = uint64(1)
        st[s, 0] = nl
        st[s, 1] = r * fr
        while st[s, 1] < uint64(1 << 56):
            st[s, 1] <<= uint64(8)
            enc_shift_low(st, s, out, op)


@cuda.jit
def k_decode(lg, feats, fidx, wb, exp_tab, hist, tpos, valid, dst, data, dpos, cum, wtmp, cum2, cnt, nn, wm, S):
    """Decode one symbol per stream. dst[s] = [code, range, r]; data: compressed bytes of all blocks, dpos[s] read position."""
    s = cuda.grid(1)
    if s < S and valid[s] != 0:
        total_in = cum_from_logits(lg, s, feats, fidx[s], 0, wb, exp_tab, cum, wtmp)
        total = esc_mix(s, total_in, cum, cum2, cnt, nn, wm)
        r = dst[s, 1] // uint64(total)
        tg = dst[s, 0] // r
        if tg > uint64(total - 1):
            tg = uint64(total - 1)
        lo = 0
        hi = 256
        while hi - lo > 1:  # largest sym with cum[sym] <= tg
            mid = (lo + hi) // 2
            if uint64(cum2[s, mid]) <= tg:
                lo = mid
            else:
                hi = mid
        sym = lo
        esc_update(s, sym, total_in, cum, cnt, nn, wm)
        dst[s, 0] -= r * uint64(cum2[s, sym])
        dst[s, 1] = r * uint64(cum2[s, sym + 1] - cum2[s, sym])
        while dst[s, 1] < uint64(1 << 56):
            dst[s, 1] <<= uint64(8)
            nb = uint64(0)
            if dpos[s, 0] < dpos[s, 1]:
                nb = uint64(data[dpos[s, 0]])
            dpos[s, 0] += 1
            dst[s, 0] = (dst[s, 0] << uint64(8)) | nb
        hist[s, tpos[s]] = uint8(sym)


@cuda.jit
def k_predict_step(hist, tpos, valid, tabs, cur, pi, pw, masks, orders, feats, S):
    s = cuda.grid(1)
    if s < S and valid[s] != 0:
        predict_one(hist, s, tpos[s], tabs, cur, pi, pw, masks[s], orders, feats, 0)


@cuda.jit
def k_update_step(hist, tpos, valid, tabs, mt, cur, pi, pw, masks, S):
    s = cuda.grid(1)
    if s < S and valid[s] != 0:
        update_one(hist, s, tpos[s], tabs, mt, cur, pi, pw, masks[s])


@cuda.jit
def k_advance(tpos, lens, valid, S):
    s = cuda.grid(1)
    if s < S and valid[s] != 0:
        tpos[s] += 1
        valid[s] = 1 if tpos[s] < lens[s] else 0


@cuda.jit
def k_prep(hist, lens, step, tpos, fidx, valid, syms, S):
    """Encoder: set the per-stream time index, validity and symbol for this step (no host round trip)."""
    s = cuda.grid(1)
    if s < S:
        t = step[0]
        tpos[s] = t
        fidx[s] = t
        valid[s] = 1 if t < lens[s] else 0
        syms[s] = int32(hist[s, t]) if t < lens[s] else 0


@cuda.jit
def k_tick(step):
    if cuda.grid(1) == 0:
        step[0] += 1


# ------------------------------------------------------------------------------------------------ host driver
def block_bounds(n, nblocks):
    bl = min(max(1, -(-n // max(nblocks, 1))), 1 << 26)
    return [(i * bl, min((i + 1) * bl, n)) for i in range(-(-n // bl))] if n else []


def bits_for(n):
    return min(22, max(12, n.bit_length()))


class Streams:
    """Predictor state and buffers for S independent blocks of (at most) L bytes."""

    def __init__(self, lens):
        S = len(lens)
        self.S, self.L = S, int(max(lens))
        bits = [bits_for(int(l)) for l in lens]
        size = 1 << max(bits)
        self.lens = cuda.to_device(np.array(lens, np.int32))
        self.masks = cuda.to_device(np.array([(1 << b) - 1 for b in bits], np.uint32))
        self.tabs = cuda.to_device(np.zeros((S, N_CTX, size), np.uint32))
        self.mt = cuda.to_device(np.zeros((S, size), np.uint32))
        self.cur = cuda.to_device(np.zeros((S, N_CTX), np.uint32))
        self.pi = cuda.to_device(np.zeros((S, 4), np.int64))
        self.pw = cuda.to_device(np.zeros((S, 2), np.uint32))
        self.orders = cuda.to_device(ORDERS)


def host_finish(low, carry, rng, cache, cache_size, out):
    """src/rc.rs Encoder::finish with Python integers (the final flush is done once per block, on the host)."""
    low = low | (carry << 64)
    hi = low + rng
    for k in range(64, -1, -1):
        m = (1 << k) - 1
        v = (low + m) & ~m
        if v < hi:
            low = v
            break
    out = list(out)
    for _ in range(9):
        lo64 = low & ((1 << 64) - 1)
        c = low >> 64
        if lo64 < 0xFF00000000000000 or c != 0:
            temp = cache
            while True:
                out.append((temp + c) & 0xFF)
                temp = 0xFF
                cache_size -= 1
                if cache_size == 0:
                    break
            cache = lo64 >> 56
        cache_size += 1
        low = (lo64 & 0x00FFFFFFFFFFFFFF) << 8
    while out and out[-1] == 0:
        out.pop()
    return bytes(out[1:]) if out else b""


def encode_blocks(model, dev, data, nblocks, tc=128):
    bounds = block_bounds(len(data), nblocks)
    S = len(bounds)
    if S == 0:
        return []
    lens = [e - s for s, e in bounds]
    L = max(lens)
    hist = np.zeros((S, L), np.uint8)
    for i, (s, e) in enumerate(bounds):
        hist[i, :e - s] = np.frombuffer(data[s:e], np.uint8)
    st = Streams(lens)
    dhist = cuda.to_device(hist)
    feats = cuda.device_array((S, L, NP), np.uint16)
    k_feats[(S + 63) // 64, 64](dhist, st.lens, st.tabs, st.mt, st.cur, st.pi, st.pw, st.masks, st.orders, feats)
    cuda.synchronize()
    h, K = model.h, model.k
    H1 = cuda.device_array((S, h), np.float32); H2 = cuda.device_array((S, h), np.float32)
    Z2 = cuda.device_array((S, h), np.int32); Zo = cuda.device_array((S, 256), np.int32)
    lg = cuda.device_array((S, 256), np.int32)
    cum = cuda.device_array((S, 257), np.uint32); wtmp = cuda.device_array((S, 256), np.uint32)
    cum2 = cuda.device_array((S, 257), np.uint32)
    cnt = cuda.to_device(np.ones((S, 256), np.uint32)); nn = cuda.to_device(np.full(S, 256, np.uint64))
    wm = cuda.to_device(np.full(S, 65536 - 65536 // 64, np.uint64))
    cap = L * 2 + 64
    out = cuda.device_array((S, cap), np.uint8)
    op = cuda.to_device(np.zeros(S, np.int64))
    stn = np.zeros((S, 5), np.uint64)
    stn[:, 1] = np.uint64(0xFFFFFFFFFFFFFFFF); stn[:, 3] = 1
    dst = cuda.to_device(stn)
    tpos = cuda.to_device(np.zeros(S, np.int32)); fidx = cuda.to_device(np.zeros(S, np.int32))
    valid = cuda.to_device(np.ones(S, np.int32))
    syms = cuda.to_device(np.zeros(S, np.int32))
    g1 = ((S * h + 255) // 256, 256)
    gg = (((h + 63) // 64, (S + 63) // 64), 256); go = (((256 + 63) // 64, (S + 63) // 64), 256)
    step = cuda.to_device(np.zeros(1, np.int32))
    gs = ((S + 63) // 64, 64)
    for t in range(L):
        k_prep[gs](dhist, st.lens, step, tpos, fidx, valid, syms, S)
        k_tick[1, 1](step)
        k_layer1[g1](dhist, feats, dev["tbl"], dev["b1"], dev["m1"], H1, tpos, fidx, S, h, K)
        gemm_nt_exact[gg[0], gg[1]](H1, dev["w2"], Z2, S, h, h)
        k_requant_hidden[g1](Z2, dev["b2"], dev["m2"], H2, S, h)
        gemm_nt_exact[go[0], go[1]](H2, dev["wo"], Zo, S, 256, h)
        k_logits[(S * 256 + 255) // 256, 256](Zo, dev["bo"], dev["mo"], feats, fidx, dev["wb"], lg, S)
        k_bias[(S + 63) // 64, 64](feats, fidx, dev["wb"], lg, S)
        k_encode[(S + 63) // 64, 64](lg, feats, fidx, dev["wb"], dev["exp"], syms, tpos, valid, dst, out, op, cum, wtmp, cum2, cnt, nn, wm, S)
    cuda.synchronize()
    stn, opn, outn = dst.copy_to_host(), op.copy_to_host(), out.copy_to_host()
    return [host_finish(int(stn[i, 0]), int(stn[i, 4]), int(stn[i, 1]), int(stn[i, 2]), int(stn[i, 3]), outn[i, :opn[i]].tolist()) for i in range(S)]


def decode_blocks(model, dev, payloads, lens):
    S = len(lens)
    L = max(lens)
    st = Streams(lens)
    hist = cuda.to_device(np.zeros((S, L), np.uint8))
    feats = cuda.device_array((S, 1, NP), np.uint16)
    h, K = model.h, model.k
    H1 = cuda.device_array((S, h), np.float32); H2 = cuda.device_array((S, h), np.float32)
    Z2 = cuda.device_array((S, h), np.int32); Zo = cuda.device_array((S, 256), np.int32)
    lg = cuda.device_array((S, 256), np.int32)
    cum = cuda.device_array((S, 257), np.uint32); wtmp = cuda.device_array((S, 256), np.uint32)
    cum2 = cuda.device_array((S, 257), np.uint32)
    cnt = cuda.to_device(np.ones((S, 256), np.uint32)); nn = cuda.to_device(np.full(S, 256, np.uint64))
    wm = cuda.to_device(np.full(S, 65536 - 65536 // 64, np.uint64))
    blob = b"".join(payloads)
    data = cuda.to_device(np.frombuffer(blob + b"\0", np.uint8).copy())
    offs = np.cumsum([0] + [len(p) for p in payloads])
    dpos = np.zeros((S, 2), np.int64)
    dst = np.zeros((S, 3), np.uint64)
    for i, p in enumerate(payloads):
        code = 0
        for j in range(8):
            code = (code << 8) | (p[j] if j < len(p) else 0)
        dst[i, 0] = code
        dst[i, 1] = 0xFFFFFFFFFFFFFFFF
        dpos[i, 0] = offs[i] + 8
        dpos[i, 1] = offs[i + 1]
    dst, dpos = cuda.to_device(dst), cuda.to_device(dpos)
    tpos = cuda.to_device(np.zeros(S, np.int32)); fidx = cuda.to_device(np.zeros(S, np.int32))
    valid = cuda.to_device((np.array(lens) > 0).astype(np.int32))
    lens_d = cuda.to_device(np.array(lens, np.int32))
    g1 = ((S * h + 255) // 256, 256)
    gg = (((h + 63) // 64, (S + 63) // 64), 256); go = (((256 + 63) // 64, (S + 63) // 64), 256)
    gs = ((S + 63) // 64, 64)
    for t in range(L):
        k_predict_step[gs](hist, tpos, valid, st.tabs, st.cur, st.pi, st.pw, st.masks, st.orders, feats, S)
        k_layer1[g1](hist, feats, dev["tbl"], dev["b1"], dev["m1"], H1, tpos, fidx, S, h, K)
        gemm_nt_exact[gg[0], gg[1]](H1, dev["w2"], Z2, S, h, h)
        k_requant_hidden[g1](Z2, dev["b2"], dev["m2"], H2, S, h)
        gemm_nt_exact[go[0], go[1]](H2, dev["wo"], Zo, S, 256, h)
        k_logits[(S * 256 + 255) // 256, 256](Zo, dev["bo"], dev["mo"], feats, fidx, dev["wb"], lg, S)
        k_bias[gs](feats, fidx, dev["wb"], lg, S)
        k_decode[gs](lg, feats, fidx, dev["wb"], dev["exp"], hist, tpos, valid, dst, data, dpos, cum, wtmp, cum2, cnt, nn, wm, S)
        k_update_step[gs](hist, tpos, valid, st.tabs, st.mt, st.cur, st.pi, st.pw, st.masks, S)
        k_advance[gs](tpos, lens_d, valid, S)
    cuda.synchronize()
    hh = hist.copy_to_host()
    return b"".join(hh[i, :lens[i]].tobytes() for i in range(S))


# ------------------------------------------------------------------------------------------------ container (same bytes as src/q8.rs)
def put_varint(v):
    o = bytearray()
    while v >= 0x80:
        o.append((v & 0x7F) | 0x80)
        v >>= 7
    o.append(v)
    return bytes(o)


def get_varint(b, pos):
    v, sh = 0, 0
    while True:
        x = b[pos]
        pos += 1
        v |= (x & 0x7F) << sh
        if x & 0x80 == 0:
            return v, pos
        sh += 7


def pack(model, data, payloads):
    crc = zlib.crc32(data) & 0xFFFFFFFF
    o = b"NCz" + bytes([6]) + struct.pack("<I", crc) + struct.pack("<I", model.fp) + put_varint(len(data)) + put_varint(len(payloads))
    o += b"".join(put_varint(len(p)) for p in payloads) + b"".join(payloads)
    if len(o) >= len(data) + 8:
        o = b"NCz" + bytes([0]) + struct.pack("<I", crc) + data
    return o


def unpack(model, b):
    assert b[:3] == b"NCz"
    crc = struct.unpack("<I", b[4:8])[0]
    if b[3] == 0:
        out = b[8:]
    else:
        assert b[3] == 6
        fp = struct.unpack("<I", b[8:12])[0]
        assert fp == model.fp, "base model mismatch"
        pos = 12
        n, pos = get_varint(b, pos)
        nb, pos = get_varint(b, pos)
        lens = []
        for _ in range(nb):
            v, pos = get_varint(b, pos)
            lens.append(v)
        pays, p = [], pos
        for l in lens:
            pays.append(b[p:p + l]); p += l
        return pays, n, nb, crc
    return out, None, None, crc


def compress(model, dev, data, nblocks):
    return pack(model, data, encode_blocks(model, dev, data, nblocks))


def decompress(model, dev, b):
    r = unpack(model, b)
    if r[1] is None:
        out = r[0]
    else:
        pays, n, nb, _ = r
        bl = block_bounds(n, nb)
        out = decode_blocks(model, dev, pays, [e - s for s, e in bl]) if n else b""
    assert zlib.crc32(out) & 0xFFFFFFFF == r[3], "checksum mismatch"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compress", "decompress"]); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--model", required=True); ap.add_argument("--blocks", type=int, default=64)
    a = ap.parse_args()
    t0 = time.time()
    model = Model(a.model)
    dev = model.to_device()
    print(f"model loaded in {time.time() - t0:.1f}s", flush=True)
    data = open(a.inp, "rb").read()
    t0 = time.time()
    res = compress(model, dev, data, a.blocks) if a.cmd == "compress" else decompress(model, dev, data)
    dt = time.time() - t0
    open(a.out, "wb").write(res)
    n = len(data) if a.cmd == "compress" else len(res)
    print(f"{a.cmd}: {len(data)} -> {len(res)} bytes in {dt:.2f}s ({n / 1024 / dt:.1f} KB/s)", flush=True)


if __name__ == "__main__":
    main()
