#!/bin/bash
# Run the full held-out benchmark: every test suite, in the order given, appending one TSV per suite.
#
#   BASE=base.ncb ZDICT_SMALL=... ZDICT_LARGE=... bench/run_all.sh <data-root> <results-dir>
#
# <data-root> is the directory built by bench/prepare_data.py (test/ must have had near-duplicates removed with
# bench/drop_near_duplicates.py). The test set is evaluated exactly once, after the model and the adapter-search
# settings were frozen on the validation set.
set -u
root=$1; res=$2
mkdir -p "$res"
for s in web python enwik8 canterbury calgary silesia1m; do
  echo "=== $s"
  bash bench/bench.sh "$root/test/$s" "$res/$s.tsv"
done
python -I bench/summarize.py "$res"/*.tsv
