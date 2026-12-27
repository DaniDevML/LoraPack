"""Totals of the validation tuning of bench/tune_base.sh.

    python -I bench/tune_table.py <out-dir>

For every configuration directory, the candidates are summed over its files. Each candidate is capped, per file, by the
base model alone (the encoder's fall-back); the last lines give the best single setting and the best per file.
"""
import glob
import os
import re
import sys

LINE = re.compile(r"candidate (.+?): (?:adapters \d+ B \+ payload \d+ B: )?(\d+) bytes$")


def read(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        m = LINE.search(line.rstrip())
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def main():
    root = sys.argv[1]
    base = {}
    configs = {os.path.basename(d): {os.path.basename(p): read(p) for p in glob.glob(os.path.join(d, "*.log"))}
               for d in sorted(glob.glob(os.path.join(root, "*"))) if os.path.isdir(d)}
    for files in configs.values():
        for f, c in files.items():
            if "base only" in c:
                base[f] = c["base only"]
    print(f"base model alone: {sum(base.values()):,} bytes on {len(base)} files")
    for name, files in configs.items():
        names = sorted({k for c in files.values() for k in c} - {"raw", "base only"})
        totals = []
        for k in names:
            if all(k in c for c in files.values()):
                totals.append((sum(min(c[k], base.get(f, c["raw"])) for f, c in files.items()), k))
        best = sum(min([v for k, v in c.items() if k != "raw"] + [base.get(f, c["raw"])]) for f, c in files.items())
        print(f"\n{name}: {len(files)} files, best per file {best:,}")
        for total, k in sorted(totals)[:6]:
            print(f"    {total:>9,}  {k}")


if __name__ == "__main__":
    main()
