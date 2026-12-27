#!/bin/bash
# The mode comparison with matched search budgets: every arm gets 16 forward and backward passes over a file.
#
#   BASE=<model> [LORAPACK=...] [FIT_LR=0.005] [RATE=1] [HYBRID_FIT=lr:rate] [FIXED=1:7:0.001:8] bench/run_fair.sh <test-dir> <rows-dir> [jobs, default 8]
#
#   two-part      base alone, or a transmitted adapter of rank 1 or 2 fitted for 8 epochs with the rate term
#   online fixed  one pass with the setting FIXED = rank:mask:lr:every (chosen on validation files before testing)
#   online search rank {1,2} x layers {all, output only} x learning rate {3e-4, 1e-3, 3e-3, 1e-2}
#   hybrid        a rank-1 adapter fitted for 8 epochs that keeps adapting: learning rate {3e-4, 1e-3, 3e-3, 1e-2}
#                 x a step every {8, 32} bytes
#
# The step size and rate weight of the fitted adapters (FIT_LR, RATE; HYBRID_FIT where the hybrid's differ), FIXED and the
# grids were chosen on validation files:
# for the MLP base the defaults, for the recurrent base what bench/tune_base.sh and tune_table.py give. FIXED is the
# first online setting, which bench/study_table.py reports as "online fixed". Restartable: files whose row exists are
# skipped.
set -eu
test=$1; rows=$2; jobs=${3:-8}

fixed=${FIXED:-1:7:0.001:8}
online=$fixed
for r in 1 2; do for m in 7 4; do for lr in 0.0003 0.001 0.003 0.01; do
  c=$r:$m:$lr:8; [ "$c" = "$fixed" ] || online=$online,$c
done; done; done
hybrid=
for lr in 0.0003 0.001 0.003 0.01; do for e in 8 32; do hybrid=${hybrid:+$hybrid,}1:7:$lr:$e; done; done

mkdir -p "$rows"
# calgary/pic is the same file as canterbury/ptt5
find "$test" -type f ! -path '*/calgary/pic' | LC_ALL=C sort > "$rows/files.txt"
"$(dirname "$0")/study.sh" "$rows" "$jobs" "$rows/files.txt" \
  --ranks 0,1,2 --masks 7 --qbits 4,5,6 --epochs 8 --rate "${RATE:-1}" --lr "${FIT_LR:-0.005}" \
  ${HYBRID_FIT:+--hybrid-fit "$HYBRID_FIT"} --online "$online" --hybrid "$hybrid"
