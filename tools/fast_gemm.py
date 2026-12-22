"""Register-blocked CUDA matrix multiplies (Numba) for the QAT trainer: 64x64 output tile per block, 4x4 per thread, K tiles of 16.
Same call signatures as the simple kernels in gpu_train.py (row-major float32):
    gemm_nt(A[M,K], B[N,K], C[M,N], bias[N], M, N, K, use_bias)   C = A B^T (+ bias)
    gemm_nn(A[M,K], B[K,N], C[M,N], M, N, K)                      C = A B
    gemm_tn(A[K,M], B[K,N], C[M,N], M, N, K)                      C = A^T B
Launch with grid2(M, N)-style helper `grid64`."""
from numba import cuda, float32

BM = BN = 64
BK = 16


def grid64(M, N):
    return ((N + BN - 1) // BN, (M + BM - 1) // BM), 256


@cuda.jit
def gemm_nt(A, Bm, C, bias, M, N, K, use_bias):
    As = cuda.shared.array((BK, BM), float32)
    Bs = cuda.shared.array((BK, BN), float32)
    tid = cuda.threadIdx.x
    tx = tid % 16
    ty = tid // 16
    m0 = cuda.blockIdx.y * BM
    n0 = cuda.blockIdx.x * BN
    acc = cuda.local.array((4, 4), float32)
    for i in range(4):
        for j in range(4):
            acc[i, j] = 0.0
    for k0 in range(0, K, BK):
        for r in range(4):
            e = tid + 256 * r
            i = e // 16
            kk = e % 16
            ga = m0 + i
            gb = n0 + i
            As[kk, i] = A[ga, k0 + kk] if (ga < M and k0 + kk < K) else float32(0.0)
            Bs[kk, i] = Bm[gb, k0 + kk] if (gb < N and k0 + kk < K) else float32(0.0)
        cuda.syncthreads()
        for kk in range(BK):
            a0 = As[kk, ty * 4]
            a1 = As[kk, ty * 4 + 1]
            a2 = As[kk, ty * 4 + 2]
            a3 = As[kk, ty * 4 + 3]
            b0 = Bs[kk, tx * 4]
            b1 = Bs[kk, tx * 4 + 1]
            b2 = Bs[kk, tx * 4 + 2]
            b3 = Bs[kk, tx * 4 + 3]
            acc[0, 0] += a0 * b0; acc[0, 1] += a0 * b1; acc[0, 2] += a0 * b2; acc[0, 3] += a0 * b3
            acc[1, 0] += a1 * b0; acc[1, 1] += a1 * b1; acc[1, 2] += a1 * b2; acc[1, 3] += a1 * b3
            acc[2, 0] += a2 * b0; acc[2, 1] += a2 * b1; acc[2, 2] += a2 * b2; acc[2, 3] += a2 * b3
            acc[3, 0] += a3 * b0; acc[3, 1] += a3 * b1; acc[3, 2] += a3 * b2; acc[3, 3] += a3 * b3
        cuda.syncthreads()
    for i in range(4):
        r = m0 + ty * 4 + i
        for j in range(4):
            c = n0 + tx * 4 + j
            if r < M and c < N:
                C[r, c] = acc[i, j] + (bias[c] if use_bias else float32(0.0))


@cuda.jit
def gemm_nn(A, Bm, C, M, N, K):
    As = cuda.shared.array((BK, BM), float32)
    Bs = cuda.shared.array((BK, BN), float32)
    tid = cuda.threadIdx.x
    tx = tid % 16
    ty = tid // 16
    m0 = cuda.blockIdx.y * BM
    n0 = cuda.blockIdx.x * BN
    acc = cuda.local.array((4, 4), float32)
    for i in range(4):
        for j in range(4):
            acc[i, j] = 0.0
    for k0 in range(0, K, BK):
        for r in range(4):
            e = tid + 256 * r
            i = e // 16
            kk = e % 16
            ga = m0 + i
            As[kk, i] = A[ga, k0 + kk] if (ga < M and k0 + kk < K) else float32(0.0)
            kb = e // 64
            j = e % 64
            gn = n0 + j
            Bs[kb, j] = Bm[k0 + kb, gn] if (k0 + kb < K and gn < N) else float32(0.0)
        cuda.syncthreads()
        for kk in range(BK):
            a0 = As[kk, ty * 4]
            a1 = As[kk, ty * 4 + 1]
            a2 = As[kk, ty * 4 + 2]
            a3 = As[kk, ty * 4 + 3]
            b0 = Bs[kk, tx * 4]
            b1 = Bs[kk, tx * 4 + 1]
            b2 = Bs[kk, tx * 4 + 2]
            b3 = Bs[kk, tx * 4 + 3]
            acc[0, 0] += a0 * b0; acc[0, 1] += a0 * b1; acc[0, 2] += a0 * b2; acc[0, 3] += a0 * b3
            acc[1, 0] += a1 * b0; acc[1, 1] += a1 * b1; acc[1, 2] += a1 * b2; acc[1, 3] += a1 * b3
            acc[2, 0] += a2 * b0; acc[2, 1] += a2 * b1; acc[2, 2] += a2 * b2; acc[2, 3] += a2 * b3
            acc[3, 0] += a3 * b0; acc[3, 1] += a3 * b1; acc[3, 2] += a3 * b2; acc[3, 3] += a3 * b3
        cuda.syncthreads()
    for i in range(4):
        r = m0 + ty * 4 + i
        for j in range(4):
            c = n0 + tx * 4 + j
            if r < M and c < N:
                C[r, c] = acc[i, j]


@cuda.jit
def gemm_tn(A, Bm, C, M, N, K):
    As = cuda.shared.array((BK, BM), float32)
    Bs = cuda.shared.array((BK, BN), float32)
    tid = cuda.threadIdx.x
    tx = tid % 16
    ty = tid // 16
    m0 = cuda.blockIdx.y * BM
    n0 = cuda.blockIdx.x * BN
    acc = cuda.local.array((4, 4), float32)
    for i in range(4):
        for j in range(4):
            acc[i, j] = 0.0
    for k0 in range(0, K, BK):
        for r in range(4):
            e = tid + 256 * r
            kk = e // 64
            i = e % 64
            ga = m0 + i
            As[kk, i] = A[k0 + kk, ga] if (k0 + kk < K and ga < M) else float32(0.0)
            gn = n0 + i
            Bs[kk, i] = Bm[k0 + kk, gn] if (k0 + kk < K and gn < N) else float32(0.0)
        cuda.syncthreads()
        for kk in range(BK):
            a0 = As[kk, ty * 4]
            a1 = As[kk, ty * 4 + 1]
            a2 = As[kk, ty * 4 + 2]
            a3 = As[kk, ty * 4 + 3]
            b0 = Bs[kk, tx * 4]
            b1 = Bs[kk, tx * 4 + 1]
            b2 = Bs[kk, tx * 4 + 2]
            b3 = Bs[kk, tx * 4 + 3]
            acc[0, 0] += a0 * b0; acc[0, 1] += a0 * b1; acc[0, 2] += a0 * b2; acc[0, 3] += a0 * b3
            acc[1, 0] += a1 * b0; acc[1, 1] += a1 * b1; acc[1, 2] += a1 * b2; acc[1, 3] += a1 * b3
            acc[2, 0] += a2 * b0; acc[2, 1] += a2 * b1; acc[2, 2] += a2 * b2; acc[2, 3] += a2 * b3
            acc[3, 0] += a3 * b0; acc[3, 1] += a3 * b1; acc[3, 2] += a3 * b2; acc[3, 3] += a3 * b3
        cuda.syncthreads()
    for i in range(4):
        r = m0 + ty * 4 + i
        for j in range(4):
            c = n0 + tx * 4 + j
            if r < M and c < N:
                C[r, c] = acc[i, j]
