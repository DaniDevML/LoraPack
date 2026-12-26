#!/usr/bin/env python3
"""Quantization-aware training of the integer MLP base model on the GPU via Numba/CUDA.

The network is the MLP of src/model.rs made large (default 2048 hidden units) and trained so that it survives integer inference:
  * all embeddings share one per-tensor int8 scale, every weight matrix has per-output-row int8 scales (symmetric, +-127);
  * hidden activations are int8 in [0, 127] with a fixed scale clip/127 (ReLU6-style clipping at `clip`);
  * the forward pass uses fake-quantised weights and activations (round to nearest), gradients use the straight-through estimator
    and update float master weights; scales are refreshed from the master weights every few steps.
Training stops after a wall-clock budget (`--time-budget`), with the learning-rate cosine defined on the elapsed fraction of that budget, and checkpoints
(master weights + Adam state) are written regularly, so a run that is cut short loses at most one checkpoint interval.

`export_q8` writes the integer model (file NCQ1) that src/q8.rs (CPU) (and tools/q8_gpu.py on the `legacy` branch, for the GPU) execute with integer arithmetic only.

    python tools/qat_train.py --train gpu/train --val gpu/val --out ckpt/q8 --h 2048 --time-budget 28800
"""
import argparse, json, math, os, queue, struct, sys, threading, time
import numpy as np
from numba import cuda, float32

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_train as g  # noqa: E402
from gpu_train import (Net, Corpus, k_gather, k_scatter, k_zero, k_adam, k_colsum, k_logit_bias, k_softmax_xent, k_wb_grad,  # noqa: E402
                       grid1, NP, NB, VOCAB)
from fast_gemm import gemm_nt, gemm_nn, gemm_tn, grid64 as grid2  # noqa: E402  (register-blocked kernels, 2-6x faster than the simple ones)

SHIFT = 30          # fixed-point shift of every requantisation multiplier
FRAC = 5            # logits are integers in units of 2**-FRAC nat
EXPN = 768          # size of the exp table (logit differences of 24 nat and more have weight 0)
EXPBITS = 24        # exp table entries are round(2**EXPBITS * exp(-d / 2**FRAC))


@cuda.jit
def k_fq_rows(dst, src, off, rows, cols, scales):
    i = cuda.grid(1)
    if i < rows * cols:
        s = scales[i // cols]
        q = math.floor(src[off + i] / s + 0.5)
        q = 127.0 if q > 127.0 else (-127.0 if q < -127.0 else q)
        dst[off + i] = q * s


@cuda.jit
def k_fq_flat(dst, src, off, n, s):
    i = cuda.grid(1)
    if i < n:
        q = math.floor(src[off + i] / s + 0.5)
        q = 127.0 if q > 127.0 else (-127.0 if q < -127.0 else q)
        dst[off + i] = q * s


@cuda.jit
def k_relu_q(Z, H, n, s):  # H = clamp(round(Z / s), 0, 127) * s
    i = cuda.grid(1)
    if i < n:
        q = math.floor(Z[i] / s + 0.5)
        q = 127.0 if q > 127.0 else (0.0 if q < 0.0 else q)
        H[i] = q * s


@cuda.jit
def k_relu_bwd_q(D, Z, n, clip):  # straight-through estimator inside (0, clip)
    i = cuda.grid(1)
    if i < n and (Z[i] <= 0.0 or Z[i] >= clip):
        D[i] = float32(0.0)


class QNet(Net):
    def __init__(self, k, d, h, maxb, seed, clip=8.0):
        super().__init__(k, d, h, maxb, seed)
        self.Pm = self.P                                   # float master weights (what Adam updates)
        self.P = cuda.device_array_like(self.Pm)           # fake-quantised copy used by forward and backward
        self.clip, self.sa = clip, clip / 127.0
        self.sw1 = cuda.device_array(h, np.float32)
        self.sw2 = cuda.device_array(h, np.float32)
        self.swo = cuda.device_array(256, np.float32)
        self.se = 1.0
        self.refresh_scales()

    def scales_host(self, pm):
        L, h, in1 = self.L, self.h, self.in1
        rows = lambda name, r, c: np.maximum(np.abs(pm[L[name]:L[name] + r * c].reshape(r, c)).max(axis=1), 1e-8) / 127.0
        se = max(float(np.abs(pm[:L["w1"]]).max()), 1e-8) / 127.0
        return se, rows("w1", h, in1).astype(np.float32), rows("w2", h, h).astype(np.float32), rows("wo", 256, h).astype(np.float32)

    def refresh_scales(self):
        pm = self.Pm.copy_to_host()
        self.se, a, b, c = self.scales_host(pm)
        self.sw1.copy_to_device(a); self.sw2.copy_to_device(b); self.swo.copy_to_device(c)

    def sync_quant(self):
        L, h, in1 = self.L, self.h, self.in1
        self.P.copy_to_device(self.Pm)
        k_fq_flat[grid1(L["w1"])](self.P, self.Pm, 0, L["w1"], np.float32(self.se))
        k_fq_rows[grid1(h * in1)](self.P, self.Pm, L["w1"], h, in1, self.sw1)
        k_fq_rows[grid1(h * h)](self.P, self.Pm, L["w2"], h, h, self.sw2)
        k_fq_rows[grid1(256 * h)](self.P, self.Pm, L["wo"], 256, h, self.swo)

    def forward(self, tok, B):
        L, h, in1, slots, d, k = self.L, self.h, self.in1, self.slots, self.d, self.k
        P = self.P
        k_gather[grid1(B * slots * d)](P, tok, self.slot_base, self.X, B, slots, d)
        W1, W2, Wo = self.view(P, "w1", (h, in1)), self.view(P, "w2", (h, h)), self.view(P, "wo", (256, h))
        b1, b2, bo = P[L["b1"]:L["b1"] + h], P[L["b2"]:L["b2"] + h], P[L["bo"]:L["bo"] + 256]
        gq, bq = grid2(B, h)
        gemm_nt[gq, bq](self.X, W1, self.Z1, b1, B, h, in1, True)
        k_relu_q[grid1(B * h)](self.Z1.reshape(-1), self.H1.reshape(-1), B * h, np.float32(self.sa))
        gemm_nt[gq, bq](self.H1, W2, self.Z2, b2, B, h, h, True)
        k_relu_q[grid1(B * h)](self.Z2.reshape(-1), self.H2.reshape(-1), B * h, np.float32(self.sa))
        g3, b3 = grid2(B, 256)
        gemm_nt[g3, b3](self.H2, Wo, self.LG, bo, B, 256, h, True)
        k_logit_bias[grid1(B * NP)](P, tok, self.LG, L["wb"], B, k)

    def step(self, tok, target, lr):
        L, h, in1, slots, d, k = self.L, self.h, self.in1, self.slots, self.d, self.k
        B = tok.shape[0]
        P, G = self.P, self.G
        self.sync_quant()
        self.forward(tok, B)
        k_zero[grid1(L["total"])](G, L["total"])
        k_softmax_xent[B, 256](self.LG, target, self.DLG, self.loss, B)
        k_wb_grad[grid1(B * NP)](G, tok, self.DLG, L["wb"], B, k)
        k_colsum[grid1(256)](self.DLG, G, L["bo"], B, 256)
        g_, b_ = grid2(256, h)
        gemm_tn[g_, b_](self.DLG, self.H2, self.view(G, "wo", (256, h)), 256, h, B)
        Wo, W2, W1 = self.view(P, "wo", (256, h)), self.view(P, "w2", (h, h)), self.view(P, "w1", (h, in1))
        g_, b_ = grid2(B, h)
        gemm_nn[g_, b_](self.DLG, Wo, self.D2, B, h, 256)
        k_relu_bwd_q[grid1(B * h)](self.D2.reshape(-1), self.Z2.reshape(-1), B * h, np.float32(self.clip))
        k_colsum[grid1(h)](self.D2, G, L["b2"], B, h)
        g2, b2_ = grid2(h, h)
        gemm_tn[g2, b2_](self.D2, self.H1, self.view(G, "w2", (h, h)), h, h, B)
        gemm_nn[g_, b_](self.D2, W2, self.D1, B, h, h)
        k_relu_bwd_q[grid1(B * h)](self.D1.reshape(-1), self.Z1.reshape(-1), B * h, np.float32(self.clip))
        k_colsum[grid1(h)](self.D1, G, L["b1"], B, h)
        g1, b1_ = grid2(h, in1)
        gemm_tn[g1, b1_](self.D1, self.X, self.view(G, "w1", (h, in1)), h, in1, B)
        gx, bx = grid2(B, in1)
        gemm_nn[gx, bx](self.D1, W1, self.DX, B, in1, h)
        k_scatter[grid1(B * slots * d)](G, tok, self.slot_base, self.DX, B, slots, d)
        self.t += 1
        # straight-through: the gradient w.r.t. the quantised weights updates the float master weights
        k_adam[grid1(L["total"])](self.Pm, G, self.M1, self.V1, L["total"], np.float32(lr),
                                  np.float32(1 - 0.9 ** self.t), np.float32(1 - 0.999 ** self.t))

    # ------------------------------------------------------------------ checkpoints
    def save_ckpt(self, path, meta):
        tmp = path + ".tmp.npz"
        np.savez(tmp, p=self.Pm.copy_to_host(), m=self.M1.copy_to_host(), v=self.V1.copy_to_host(), t=self.t, meta=json.dumps(meta))
        os.replace(tmp, path + ".npz")

    def load_ckpt(self, path):
        z = np.load(path + ".npz")
        self.Pm.copy_to_device(z["p"]); self.M1.copy_to_device(z["m"]); self.V1.copy_to_device(z["v"])
        self.t = int(z["t"])
        self.refresh_scales()
        return json.loads(str(z["meta"]))


def export_q8(net, path):
    """Write the integer model: int8 tensors, per-row fixed-point multipliers, int32 biases, integer exp table."""
    L, h, in1, d, k = net.L, net.h, net.in1, net.d, net.k
    pm = net.Pm.copy_to_host().astype(np.float64)
    se, sw1, sw2, swo = [np.asarray(x, np.float64) for x in net.scales_host(pm.astype(np.float32))]
    sa = net.sa
    rnd = lambda x: np.floor(x + 0.5)
    q8 = lambda x, s: np.clip(rnd(x / s), -127, 127).astype(np.int8)
    emb, pemb, bemb = (q8(pm[L[n]:L[nx]], se) for n, nx in (("emb", "pemb"), ("pemb", "bemb"), ("bemb", "w1")))
    w1 = q8(pm[L["w1"]:L["b1"]].reshape(h, in1), sw1[:, None])
    w2 = q8(pm[L["w2"]:L["b2"]].reshape(h, h), sw2[:, None])
    wo = q8(pm[L["wo"]:L["bo"]].reshape(256, h), swo[:, None])
    b1 = rnd(pm[L["b1"]:L["w2"]] / (sw1 * se)).astype(np.int64)
    b2 = rnd(pm[L["b2"]:L["wo"]] / (sw2 * sa)).astype(np.int64)
    bo = rnd(pm[L["bo"]:L["wb"]] / (swo * sa)).astype(np.int64)
    m1 = rnd(sw1 * se / sa * 2.0 ** SHIFT).astype(np.int64)
    m2 = rnd(sw2 * sa / sa * 2.0 ** SHIFT).astype(np.int64)
    mo = rnd(swo * sa * 2.0 ** FRAC * 2.0 ** SHIFT).astype(np.int64)
    wb = rnd(pm[L["wb"]:L["total"]] * 2.0 ** FRAC).astype(np.int64)
    assert max(m1.max(), m2.max(), mo.max()) < 2 ** 31, "multiplier overflow"
    assert max(abs(b1).max(), abs(b2).max(), abs(bo).max()) < 2 ** 30
    exp_tab = rnd(2.0 ** EXPBITS * np.exp(-np.arange(EXPN) / 2.0 ** FRAC)).astype(np.uint32)
    with open(path, "wb") as f:
        f.write(b"NCQ1" + struct.pack("<8I", 1, k, d, h, SHIFT, FRAC, EXPN, EXPBITS))
        f.write(struct.pack("<f", float(sa)))
        for a in (emb, pemb, bemb, w1):
            f.write(a.astype(np.int8).tobytes())
        for a in (m1, b1):
            f.write(a.astype("<i4").tobytes())
        f.write(w2.astype(np.int8).tobytes())
        for a in (m2, b2):
            f.write(a.astype("<i4").tobytes())
        f.write(wo.astype(np.int8).tobytes())
        for a in (mo, bo, wb):
            f.write(a.astype("<i4").tobytes())
        f.write(exp_tab.astype("<u4").tobytes())
    return os.path.getsize(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val"); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=12); ap.add_argument("--d", type=int, default=16); ap.add_argument("--h", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--clip", type=float, default=8.0); ap.add_argument("--time-budget", type=float, default=600.0)
    ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ckpt-every", type=float, default=600.0); ap.add_argument("--eval-every", type=float, default=0.0)
    ap.add_argument("--scale-every", type=int, default=20); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=0, help="train for this many steps (schedule by step, not by time)")
    a = ap.parse_args()
    t0 = time.time()
    tr = Corpus(a.train, a.k)
    va = Corpus(a.val, a.k) if a.val else None
    print(f"corpus {tr.n:,} bytes loaded in {time.time() - t0:.0f}s", flush=True)
    net = QNet(a.k, a.d, a.h, max(a.batch, 2048), a.seed, a.clip)
    print(f"{net.L['total']:,} parameters (H={a.h}, int8 model {net.L['total'] / 1e6:.1f} MB)", flush=True)
    elapsed0, step0 = 0.0, 0
    if a.resume and os.path.exists(a.out + ".npz"):
        meta = net.load_ckpt(a.out)
        elapsed0, step0 = meta["elapsed"], net.t
        print(f"resumed at step {step0}, {elapsed0:.0f}s of training already done", flush=True)
    q = queue.Queue(maxsize=8)

    def producer():
        r = np.random.default_rng(a.seed + 1 + step0)
        while True:
            q.put(tr.batch(np.sort(r.integers(0, tr.n, a.batch))))

    threading.Thread(target=producer, daemon=True).start()
    start = time.time(); last_ckpt = start; last_eval = start; acc = 0.0; cnt = 0; step = step0
    while True:
        el = elapsed0 + time.time() - start
        frac = step / a.steps if a.steps else el / a.time_budget
        if frac >= 1.0 or (a.max_steps and step - step0 >= a.max_steps):
            break
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac)))
        if step % a.scale_every == 0:
            net.refresh_scales()
        tok, tg = q.get()
        net.step(cuda.to_device(tok), cuda.to_device(tg), lr)
        step += 1
        acc += 0.0; cnt += 1
        if step % 100 == 0:
            ls = float(net.loss.copy_to_host()[0]); net.loss.copy_to_device(np.zeros(1, np.float32))
            print(f"step {step:>7}  {ls / (100 * a.batch) / math.log(2):.3f} bits/byte  lr {lr:.2e}  {(step - step0) * a.batch / (time.time() - start):.0f} samples/s  {el:.0f}s/{a.time_budget:.0f}s", flush=True)
        if time.time() - last_ckpt > a.ckpt_every:
            net.save_ckpt(a.out, {"elapsed": elapsed0 + time.time() - start, "h": a.h, "d": a.d, "k": a.k, "clip": a.clip})
            export_q8(net, a.out + ".q8")
            last_ckpt = time.time()
            print(f"  checkpoint saved at step {step}", flush=True)
        if va is not None and a.eval_every and time.time() - last_eval > a.eval_every:
            net.refresh_scales(); net.sync_quant()
            print(f"  validation {g.evaluate(net, va):.4f} bits/byte (QAT simulation, float softmax)", flush=True)
            last_eval = time.time()
    net.refresh_scales()
    net.save_ckpt(a.out, {"elapsed": elapsed0 + time.time() - start, "h": a.h, "d": a.d, "k": a.k, "clip": a.clip})
    size = export_q8(net, a.out + ".q8")
    print(f"exported {a.out}.q8 ({size / 1e6:.2f} MB) after {step} steps, {elapsed0 + time.time() - start:.0f}s of training", flush=True)
    if va is not None:
        net.sync_quant()
        print(f"final validation {g.evaluate(net, va):.4f} bits/byte (QAT simulation, float softmax)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
