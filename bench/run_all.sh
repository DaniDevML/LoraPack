#!/bin/bash
# Run the full held-out benchmark: every test suite, appending one TSV per suite.
#
#   BASE=base.ncb ZDICT_SMALL=... ZDICT_LARGE=... [LORAPACK=...] [SEED=0] bench/run_all.sh <data-root> <results-dir>
#
# <data-root> is the directory built by bench/prepare_data.py (test/ must have had near-duplicates removed with
# bench/drop_near_duplicates.py). The test set is evaluated after the model and the adapter-search settings were
# frozen on the validation set. The suites run as four parallel streams to use the machine; timings in the TSVs are
# therefore inflated and are not a speed measurement (measure speed on an idle machine).
#
# Calgary's `pic` is byte-identical to Canterbury's `ptt5`: it is not run twice, its row is copied from ptt5.
set -u
root=$1; res=$2
mkdir -p "$res"
parent=$(mktemp -d)
nopic="$parent/calgary" # the suite column is the directory name
mkdir -p "$nopic"
for f in "$root"/test/calgary/*; do [ "$(basename "$f")" = pic ] || cp "$f" "$nopic/"; done
run() { echo "=== $1"; bash bench/bench.sh "$2" "$res/$1.tsv" > "$res/$1.log" 2>&1; }
{ run web "$root/test/web"; run python "$root/test/python"; run enwik8 "$root/test/enwik8"; } &
run canterbury "$root/test/canterbury" &
run calgary "$nopic" &
run silesia1m "$root/test/silesia1m" &
wait
# calgary/pic == canterbury/ptt5
cmp -s "$root/test/calgary/pic" "$root/test/canterbury/ptt5" && \
  awk -F'\t' -v OFS='\t' '$2=="ptt5"{ $1="calgary"; $2="pic"; print }' "$res/canterbury.tsv" >> "$res/calgary.tsv"
rm -rf "$parent"
python -I bench/summarize.py "$res"/*.tsv
