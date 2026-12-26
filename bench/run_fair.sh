#!/bin/bash
# The mode comparison with matched search budgets: every arm gets 16 forward and backward passes over a file.
#
#   BASE=<base.ncb> [LORAPACK=...] bench/run_fair.sh <test-dir> <rows-dir> [parallel jobs, default 8]
#
#   two-part      base alone, or a transmitted adapter of rank 1 or 2 fitted for 8 epochs with the rate term
#   online fixed  one pass, rank 1, all layers, a step every 8 bytes, learning rate 0.001 (fixed before testing)
#   online search rank {1,2} x layers {all, output only} x learning rate {3e-4, 1e-3, 3e-3, 1e-2}
#   hybrid        a rank-1 adapter fitted for 8 epochs that keeps adapting: learning rate {3e-4, 1e-3, 3e-3, 1e-2}
#                 x a step every {8, 32} bytes
#
# The rate weight (1) and the hybrid's grid were chosen on validation files. Restartable: files whose row exists are
# skipped. Summarize with bench/study_table.py.
set -eu
test=$1; rows=$2; jobs=${3:-8}

online=1:7:0.001:8
for r in 1 2; do for m in 7 4; do for lr in 0.0003 0.001 0.003 0.01; do
  c=$r:$m:$lr:8; [ "$c" = 1:7:0.001:8 ] || online=$online,$c
done; done; done
hybrid=
for lr in 0.0003 0.001 0.003 0.01; do for e in 8 32; do hybrid=${hybrid:+$hybrid,}1:7:$lr:$e; done; done

mkdir -p "$rows"
# calgary/pic is the same file as canterbury/ptt5
find "$test" -type f ! -path '*/calgary/pic' | LC_ALL=C sort > "$rows/files.txt"
"$(dirname "$0")/study.sh" "$rows" "$jobs" "$rows/files.txt" \
  --ranks 0,1,2 --masks 7 --qbits 4,5,6 --epochs 8 --rate 1 --online "$online" --hybrid "$hybrid"
