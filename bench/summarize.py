#!/usr/bin/env python3
"""Aggregate bench.sh TSV files.

    python -I bench/summarize.py results/*.tsv

Per suite: total bytes of each compressor, ratio to gzip -9, mean per-file compression ratio, and the number of files
on which Lorapack (with adapters) is smaller than every baseline. Also prints the adapter gain.
"""
import csv, sys

COLS = ["gzip", "bzip2", "xz", "zstd", "zstd_dict_small", "zstd_dict_large", "brotli", "lp_base", "lp_best"]


def main(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rd = csv.DictReader(f, delimiter="\t")
            if rd.fieldnames and "suite" in rd.fieldnames and "lp_best" in rd.fieldnames:  # skip the overlap tables
                rows += list(rd)
    suites = []
    for r in rows:
        if r["suite"] not in suites:
            suites.append(r["suite"])
    print(f"{'suite':<12}{'files':>6}{'raw':>12}" + "".join(f"{c:>16}" for c in COLS))
    for s in suites:
        rs = [r for r in rows if r["suite"] == s]
        tot = {c: sum(int(r[c]) for r in rs) for c in COLS}
        raw = sum(int(r["raw"]) for r in rs)
        print(f"{s:<12}{len(rs):>6}{raw:>12,}" + "".join(f"{tot[c]:>16,}" for c in COLS))
        print(f"{'  vs gzip':<30}" + "".join(f"{100 * (tot[c] / tot['gzip'] - 1):>+15.1f}%" for c in COLS))
        mean = {c: sum(int(r["raw"]) / max(int(r[c]), 1) for r in rs) / len(rs) for c in COLS}
        print(f"{'  mean ratio':<30}" + "".join(f"{mean[c]:>16.2f}" for c in COLS))
        base = [c for c in COLS if c not in ("lp_base", "lp_best") and tot[c] > 0]
        wins = sum(1 for r in rs if int(r["lp_best"]) < min(int(r[c]) for c in base if int(r[c]) > 0))
        adapt = sum(1 for r in rs if int(r["lp_best"]) < int(r["lp_base"]))
        print(f"  Lorapack smallest on {wins}/{len(rs)} files; adapters used on {adapt}/{len(rs)}; "
              f"adapter gain {100 * (1 - tot['lp_best'] / tot['lp_base']):.2f}%; "
              f"failures {sum(r['ok'] != 'ok' for r in rs)}")


if __name__ == "__main__":
    main(sys.argv[1:])
