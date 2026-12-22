#!/usr/bin/env python3
"""Cross-device bit-exactness check for the integer model.

For each (file, blocks): encode on the CPU (Rust, src/q8.rs) and on the GPU (tools/q8_gpu.py) and require the two compressed files to be
byte-identical; then decode the GPU-encoded file on the CPU and the CPU-encoded file on the GPU and require the original back. The CPU is
also run with its portable (non-AVX2) code path (LORAPACK_NO_AVX2=1) on the decode side. Writes a TSV and exits non-zero on any mismatch.

    python tools/q8_crosscheck.py --model m.q8 --bin lorapack_q8.exe --out crosscheck.tsv file1:16 file2:64 ...
"""
import argparse, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q8_gpu as q  # noqa: E402


def cpu(binary, args, env=None):
    t0 = time.time()
    e = dict(os.environ)
    e.update(env or {})
    r = subprocess.run([binary] + args, capture_output=True, text=True, env=e)
    assert r.returncode == 0, r.stderr
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--bin", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default=".")
    ap.add_argument("files", nargs="+", help="path:blocks")
    a = ap.parse_args()
    model = q.Model(a.model)
    dev = model.to_device()
    bad = 0
    with open(a.out, "w") as out:
        out.write("file\traw\tblocks\tcompressed\tgpu_file_equals_cpu_file\tcpu_decodes_gpu_file\tcpu_portable_decodes_gpu_file\tgpu_decodes_cpu_file\tt_cpu_enc\tt_gpu_enc\tt_cpu_dec\tt_gpu_dec\n")
        for spec in a.files:
            path, nb = spec.rsplit(":", 1)
            nb = int(nb)
            data = open(path, "rb").read()
            f_cpu, f_gpu, f_out = (os.path.join(a.tmp, n) for n in ("x_cpu.ncz", "x_gpu.ncz", "x_dec.bin"))
            t_ce = cpu(a.bin, ["compress", path, f_cpu, "--base", a.model, "--blocks", str(nb)])
            t0 = time.time()
            gpu_bytes = q.compress(model, dev, data, nb)
            t_ge = time.time() - t0
            open(f_gpu, "wb").write(gpu_bytes)
            cpu_bytes = open(f_cpu, "rb").read()
            same = gpu_bytes == cpu_bytes
            t_cd = cpu(a.bin, ["decompress", f_gpu, f_out, "--base", a.model])
            c_ok = open(f_out, "rb").read() == data
            cpu(a.bin, ["decompress", f_gpu, f_out, "--base", a.model], {"LORAPACK_NO_AVX2": "1"})
            p_ok = open(f_out, "rb").read() == data
            t0 = time.time()
            g_ok = q.decompress(model, dev, cpu_bytes) == data
            t_gd = time.time() - t0
            ok = same and c_ok and p_ok and g_ok
            bad += not ok
            row = [path, len(data), nb, len(gpu_bytes), same, c_ok, p_ok, g_ok, f"{t_ce:.1f}", f"{t_ge:.1f}", f"{t_cd:.1f}", f"{t_gd:.1f}"]
            out.write("\t".join(str(x) for x in row) + "\n")
            out.flush()
            print(("OK   " if ok else "FAIL ") + f"{os.path.basename(path)} blocks={nb}: {len(data)} -> {len(gpu_bytes)} bytes", flush=True)
    print(f"{len(a.files)} cases, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
