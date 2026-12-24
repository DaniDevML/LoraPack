"""cuBLAS matrix products on Numba device arrays, through ctypes (the DLL of the installed CUDA toolkit; nothing to download).

For training only: the coder never uses it (its integer products are written by hand so that they are the same on every device).
Arrays are row-major float32; `gemm(A, B, C, ta, tb)` computes C = op(A) @ op(B) (+ C with beta=1), where op is the transpose if the flag is set.
"""
import ctypes as ct, glob, os

from numba import cuda

_lib = None
_h = ct.c_void_p()


def _load():
    global _lib
    if _lib is not None:
        return
    root = os.environ.get("CUDA_PATH")
    assert root, "CUDA_PATH is not set"
    d = os.path.join(root, "bin")
    os.add_dll_directory(d)
    name = sorted(glob.glob(os.path.join(d, "cublas64_*.dll")))[0]
    cuda.current_context()  # Numba's context has to exist and be current before cuBLAS attaches to it
    lib = ct.CDLL(name)
    lib.cublasCreate_v2.argtypes = [ct.POINTER(ct.c_void_p)]
    lib.cublasSgemm_v2.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int,
                                   ct.c_void_p, ct.c_int, ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int]
    assert lib.cublasCreate_v2(ct.byref(_h)) == 0, "cublasCreate failed"
    _lib = lib


def ptr(a):
    return ct.c_void_p(a.__cuda_array_interface__["data"][0])


def gemm(A, B, C, ta=False, tb=False, alpha=1.0, beta=0.0):
    """C[m,n] = alpha * op(A) op(B) + beta * C for row-major 2-D device arrays."""
    _load()
    m, k = A.shape[::-1] if ta else A.shape
    k2, n = B.shape[::-1] if tb else B.shape
    assert k == k2 and C.shape == (m, n), (A.shape, B.shape, C.shape, ta, tb)
    # a row-major matrix is the column-major view of its transpose: C^T = op(B)^T op(A)^T
    al, be = ct.c_float(alpha), ct.c_float(beta)
    st = _lib.cublasSgemm_v2(_h, int(tb), int(ta), n, m, k, ct.byref(al), ptr(B), B.shape[1], ptr(A), A.shape[1], ct.byref(be), ptr(C), C.shape[1])
    assert st == 0, f"cublasSgemm status {st}"
