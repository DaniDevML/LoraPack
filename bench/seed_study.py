#!/usr/bin/env python3
"""Repeat the two adaptation modes on the benchmark-corpus files with further seeds.

    cargo build --release --features seed-study --target-dir target-seed
    python -I bench/seed_study.py --test <data>/test --base base.ncb --bin <lorapack> --seed-bin target-seed/release/lorapack \
        --out bench/results [--seeds 1 2] [--workers 4]

  online      every distinct corpus file, the fixed online configuration, initial adapter seed s (needs the seed-study build)
              -> <out>/online_seed<s>/<suite>.tsv
  transmitted the 13 binary files, the adapter search of bench/bench.sh with --seed s (the text-like files were already repeated)
              -> <out>/seed<s>/<suite>_binary.tsv
Every output is decoded and compared. Finished rows are skipped, so the script can be stopped and started again. Processes run
below normal priority. The adapter search uses all CPU threads and its result depends on their number (i7-8700: 12).
"""
import argparse, os, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

SUITES = ("canterbury", "calgary", "silesia1m")
BINARY = {"kennedy.xls", "ptt5", "sum", "geo", "obj1", "obj2", "mozilla.1m", "mr.1m", "ooffice.1m", "osdb.1m", "sao.1m",
          "x-ray.1m", "reymont.1m"}
ONLINE_CFG = "1:7:0.001:8"      # the configuration fixed in advance (bench/bench_online.sh)
LOW = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
write_lock = threading.Lock()


def search_args(n):             # the same rule by file size as bench/bench.sh
    if n < 200000:
        return ["--ranks", "0,1,2", "--masks", "4,7", "--qbits", "4,5,6", "--epochs", "15", "--batch", "128"]
    if n < 600000:
        return ["--ranks", "0,1,2", "--masks", "4,7", "--qbits", "4,5,6", "--epochs", "10", "--batch", "256"]
    return ["--ranks", "0,1", "--masks", "7", "--qbits", "4,5,6", "--epochs", "10", "--batch", "256"]


def done_files(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {line.split("\t")[1] for line in f.read().splitlines()[1:]}


def run_one(binary, base, path, extra, env):
    """Compress, decompress, compare. Returns (compressed size, stderr of compress, ok, seconds to compress)."""
    with tempfile.TemporaryDirectory() as tmp:
        c, d = os.path.join(tmp, "c"), os.path.join(tmp, "d")
        t = time.time()
        r = subprocess.run([binary, "compress", path, c, "--base", base] + extra, env=env, capture_output=True, text=True, creationflags=LOW)
        t = time.time() - t
        if r.returncode:
            raise RuntimeError(f"compress failed on {path}: {r.stderr[-400:]}")
        r2 = subprocess.run([binary, "decompress", c, d, "--base", base], env=env, capture_output=True, creationflags=LOW)
        ok = r2.returncode == 0 and open(d, "rb").read() == open(path, "rb").read()
        return os.path.getsize(c), r.stderr, "ok" if ok else "FAIL", t


def append(path, header, row):
    with write_lock:
        new = not os.path.exists(path)
        with open(path, "a", newline="\n") as f:
            if new:
                f.write(header + "\n")
            f.write(row + "\n")
    print(time.strftime("%H:%M:%S"), os.path.basename(os.path.dirname(path)), row.replace("\t", " "), flush=True)


def main():
    ap = argparse.ArgumentParser()
    for name in ("test", "base", "bin", "seed-bin", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--workers", type=int, default=4, help="parallel online jobs (each uses one thread)")
    a = ap.parse_args()
    files = []
    for s in SUITES:
        for name in sorted(os.listdir(os.path.join(a.test, s))):
            if not (s == "calgary" and name == "pic"):        # byte-identical to canterbury/ptt5
                p = os.path.join(a.test, s, name)
                files.append((s, name, p, os.path.getsize(p)))
    files.sort(key=lambda f: f[3])

    def online(job):
        seed, (suite, name, path, n) = job
        out = os.path.join(a.out, f"online_seed{seed}", suite + ".tsv")
        env = dict(os.environ, LORAPACK_ONLINE_SEED=str(seed))
        _, log, ok, _ = run_one(a.seed_bin, a.base, path, ["--ranks", "0", "--online", ONLINE_CFG], env)
        size = lambda tag: next(int(line.split(":")[-1].split()[0]) for line in log.splitlines() if "candidate " + tag in line)
        append(out, "suite\tfile\traw\tbase_only\tonline_1\tok", f"{suite}\t{name}\t{n}\t{size('base only')}\t{size('online')}\t{ok}")

    jobs = []
    for seed in a.seeds:
        os.makedirs(os.path.join(a.out, f"online_seed{seed}"), exist_ok=True)
        jobs += [(seed, f) for f in files if f[1] not in done_files(os.path.join(a.out, f"online_seed{seed}", f[0] + ".tsv"))]
    print(f"online: {len(jobs)} runs to do", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(online, jobs))

    for seed in a.seeds:
        d = os.path.join(a.out, f"seed{seed}")
        os.makedirs(d, exist_ok=True)
        for suite, name, path, n in files:
            out = os.path.join(d, suite + "_binary.tsv")
            if name not in BINARY or name in done_files(out):
                continue
            size, _, ok, t = run_one(a.bin, a.base, path, search_args(n) + ["--seed", str(seed)], dict(os.environ))
            append(out, "suite\tfile\traw\tlp_best\tok\tt_compress", f"{suite}\t{name}\t{n}\t{size}\t{ok}\t{t:.1f}")
    print("all done", flush=True)


if __name__ == "__main__":
    main()
