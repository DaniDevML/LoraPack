#!/usr/bin/env python3
"""Move evaluation files that are near-duplicates of training data out of the way.

    python -I bench/drop_near_duplicates.py <overlap.tsv> <excluded-dir> [threshold-percent=20]

<overlap.tsv> is the output of `cargo run --release --example overlap -- <train-dir> <eval-dir>`. Any file for which
more than the threshold percentage of 32-byte windows occurs in the training data is moved to <excluded-dir>.
The rule looks only at overlap with the training data, never at how any compressor performs on the file.
"""
import os, shutil, sys

tsv, dest = sys.argv[1], sys.argv[2]
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
for line in open(tsv):
    parts = line.rstrip("\n").split("\t")
    if parts[0] == "SUITE":
        continue
    path, pct = parts[0], float(parts[2].rstrip("%"))
    if pct > thr:
        suite = os.path.basename(os.path.dirname(path))
        os.makedirs(os.path.join(dest, suite), exist_ok=True)
        shutil.move(path, os.path.join(dest, suite, os.path.basename(path)))
        print(f"excluded {path} ({pct:.1f}% of its windows occur in the training data)")
