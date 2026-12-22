#!/usr/bin/env python3
"""Bits per byte per test suite for several result sets side by side.

    python bench/compare_models.py "MLP base=bench/results:lp_base" "MLP +LoRA=bench/results:lp_best" "Q8=out/q8.tsv:q8" ...

Each argument is  label=path:column  where path is a TSV file or a directory of per-suite TSV files (rows have `suite`, `file`, `raw`).
Bits per byte of a suite = 8 * sum(column) / sum(raw) over the files present in *all* result sets. Also prints the totals over all files,
and the same table in bytes. Files whose round trip failed (`ok` column not "ok") make the script exit with an error.
"""
import csv, glob, os, sys

ORDER = ["enwik8", "web", "python", "canterbury", "calgary", "silesia1m"]


def load(path, col):
    paths = sorted(glob.glob(os.path.join(path, "*.tsv"))) if os.path.isdir(path) else [path]
    rows = {}
    for p in paths:
        with open(p) as f:
            rd = csv.DictReader(f, delimiter="\t")
            if not rd.fieldnames or col not in rd.fieldnames or "suite" not in rd.fieldnames:
                continue
            for r in rd:
                if r.get("ok", "ok") != "ok":
                    print(f"FAILED round trip: {p} {r['file']}", file=sys.stderr)
                    sys.exit(1)
                rows[(r["suite"], r["file"])] = (int(r["raw"]), int(r[col]))
    return rows


def main():
    sets = []
    for a in sys.argv[1:]:
        label, rest = a.split("=", 1)
        path, col = rest.rsplit(":", 1)
        sets.append((label, load(path, col)))
    common = set.intersection(*[set(r) for _, r in sets])
    suites = [s for s in ORDER if any(k[0] == s for k in common)]
    print(f"{len(common)} files common to all sets")
    for unit in ("bits per byte", "bytes"):
        print(f"\n{unit}")
        print(f"{'suite':<12}{'raw':>12}" + "".join(f"{l:>16}" for l, _ in sets))
        for s in suites + ["ALL"]:
            ks = [k for k in common if s == "ALL" or k[0] == s]
            raw = sum(sets[0][1][k][0] for k in ks)
            cells = []
            for _, r in sets:
                t = sum(r[k][1] for k in ks)
                cells.append(f"{8 * t / raw:.3f}" if unit == "bits per byte" else f"{t:,}")
            print(f"{s:<12}{raw:>12,}" + "".join(f"{c:>16}" for c in cells))


if __name__ == "__main__":
    main()
