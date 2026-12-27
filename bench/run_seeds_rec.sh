#!/bin/bash
# Repeats two arms of the mode comparison with the recurrent base on the benchmark-corpus files with further seeds: the
# transmitted adapter (--seed s: initialisation and order of the training samples) and fixed online adaptation (the
# initial adapter, which needs a build with --features seed-study). Seed 0 is bench/results_rec_fair/test.tsv.
#
#   BASE=<model> LORAPACK=... SEEDBIN=<seed-study build> bench/run_seeds_rec.sh <test-dir> <out-dir> [jobs=8] [seeds="1 2"]
#
# <out-dir>/<suite>__<file>.<arm>.<seed>.row holds "suite file raw arm seed compressed". Every output is decompressed and
# compared. Restartable: finished rows are skipped.
set -eu
test=$1; out=$2; jobs=${3:-8}; seeds=${4:-1 2}
export LORAPACK=${LORAPACK:?} SEEDBIN=${SEEDBIN:?} BASE=${BASE:?set BASE to the base model} LORAPACK_THREADS=1
export OUT=$out LORAPACK_SHARE_DIR=$out FIXED=${FIXED:-2:7:0.003:8}
mkdir -p "$out"

one() { # arm seed file
  local arm=$1 s=$2 f=$3 n batch key bin
  key="$OUT/$(basename "$(dirname "$f")")__$(basename "$f").$arm.$s"
  [ -s "$key.row" ] && return 0
  n=$(wc -c < "$f" | tr -d ' ')
  batch=256; [ "$n" -lt 200000 ] && batch=128
  if [ "$arm" = online ]; then
    bin=$SEEDBIN
    LORAPACK_ONLINE_SEED=$s "$bin" compress "$f" "$key.lp" --base "$BASE" --ranks "" --online "$FIXED" 2> "$key.log" \
      && LORAPACK_ONLINE_SEED=$s "$bin" decompress "$key.lp" "$key.dec" --base "$BASE" 2>> "$key.log"
  else
    bin=$LORAPACK
    "$bin" compress "$f" "$key.lp" --base "$BASE" --batch "$batch" --ranks 0,1,2 --masks 7 --qbits 4,5,6 --epochs 8 \
      --rate 0.25 --lr 0.03 --seed "$s" 2> "$key.log" && "$bin" decompress "$key.lp" "$key.dec" --base "$BASE" 2>> "$key.log"
  fi || { echo "FAILED: $key" >&2; return 1; }
  cmp -s "$f" "$key.dec" || { echo "FAILED round trip: $key" >&2; return 1; }
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(basename "$(dirname "$f")")" "$(basename "$f")" "$n" "$arm" "$s" \
    "$(wc -c < "$key.lp" | tr -d ' ')" > "$key.row"
  rm -f "$key.lp" "$key.dec"
  echo "$(basename "$key") done"
}
export -f one

# the distinct corpus files, largest first; calgary/pic is the same file as canterbury/ptt5
ls -S "$test"/canterbury/* "$test"/calgary/* "$test"/silesia1m/* | grep -v '/calgary/pic$' | while read -r f; do
  for s in $seeds; do printf '%s\0%s\0%s\0' two_part "$s" "$f" online "$s" "$f"; done
done | xargs -0 -P "$jobs" -n 3 bash -c 'one "$0" "$1" "$2"'
echo "rows: $(ls "$out"/*.row 2>/dev/null | wc -l)"
