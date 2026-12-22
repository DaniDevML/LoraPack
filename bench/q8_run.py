#!/usr/bin/env python3
"""Run the integer model (CPU engine) over a test tree: compress, decompress, verify, record sizes and times.

    python bench/q8_run.py <test-root> <out.tsv> --model m.q8 --bin lorapack.exe [--workers 12] [--blocks 1]

<test-root> holds one directory per suite (web, python, enwik8, canterbury, calgary, silesia1m). Files are processed largest first, `workers`
at a time, one single-threaded lorapack process per file, so the times in the TSV are inflated by the parallel load (single-process speed
is measured separately). Every file is decoded again and compared byte for byte.
"""
import argparse, concurrent.futures as cf, os, re, subprocess, sys, time


def one(args):
    path, model, binary, blocks, tmp = args
    suite, name = os.path.basename(os.path.dirname(path)), os.path.basename(path)
    c, d = os.path.join(tmp, f"{suite}_{name}.ncz"), os.path.join(tmp, f"{suite}_{name}.out")
    t0 = time.time()
    r = subprocess.run([binary, "compress", path, c, "--base", model, "--blocks", str(blocks)], capture_output=True, text=True)
    t1 = time.time()
    r2 = subprocess.run([binary, "decompress", c, d, "--base", model], capture_output=True, text=True)
    t2 = time.time()
    ok = r.returncode == 0 and r2.returncode == 0 and open(path, "rb").read() == open(d, "rb").read()
    size = os.path.getsize(c) if os.path.exists(c) else -1
    for f in (c, d):
        if os.path.exists(f):
            os.remove(f)
    return suite, name, os.path.getsize(path), size, "ok" if ok else "FAIL", t1 - t0, t2 - t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--bin", required=True)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--suites", default="web,python,enwik8,canterbury,calgary,silesia1m")
    a = ap.parse_args()
    tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "q8_tmp")
    os.makedirs(tmp, exist_ok=True)
    jobs = []
    for s in a.suites.split(","):
        d = os.path.join(a.root, s)
        jobs += [(os.path.join(d, f), a.model, a.bin, a.blocks, tmp) for f in sorted(os.listdir(d))]
    jobs.sort(key=lambda j: -os.path.getsize(j[0]))
    rows = []
    with open(a.out, "w") as out:
        out.write("suite\tfile\traw\tq8\tok\tt_compress\tt_decompress\n")
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for r in ex.map(one, jobs):
                rows.append(r)
                out.write("\t".join(str(x) if not isinstance(x, float) else f"{x:.1f}" for x in r) + "\n")
                out.flush()
                print(r, flush=True)
    bad = [r for r in rows if r[4] != "ok"]
    print(f"{len(rows)} files, {len(bad)} failures")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
