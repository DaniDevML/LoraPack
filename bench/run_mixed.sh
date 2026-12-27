#!/bin/bash
# The context-model mode on a set of files, one setting fixed in advance, each output decompressed and compared.
#
#   BASE=<base.ncr> [LORAPACK=...] [FIXED=2:7:0.003:8] bench/run_mixed.sh <out-dir> <jobs> <file>...
#
# <out-dir>/<name>.row holds "name <tab> bytes <tab> compressed". Restartable: files with a row are skipped.
set -eu
out=$1; jobs=$2; shift 2
export LORAPACK=${LORAPACK:-./target/release/lorapack} BASE=${BASE:?set BASE to the base model} LORAPACK_THREADS=1
export OUT=$out FIXED=${FIXED:-2:7:0.003:8} LORAPACK_SHARE_DIR=$out
mkdir -p "$out"

one() {
  local f=$1 key
  key="$OUT/$(basename "$f")"
  [ -s "$key.row" ] && return 0
  "$LORAPACK" compress "$f" "$key.lp" --base "$BASE" --ranks "" --mixed "$FIXED" --checkpoint "$key.ck" \
    --checkpoint-every 900 2> "$key.log" || { echo "FAILED compress: $f" >&2; return 1; }
  "$LORAPACK" decompress "$key.lp" "$key.dec" --base "$BASE" --checkpoint "$key.dck" --checkpoint-every 900 \
    2>> "$key.log" && cmp -s "$f" "$key.dec" || { echo "FAILED round trip: $f" >&2; return 1; }
  rm -f "$key.dec"
  printf '%s\t%s\t%s\n' "$(basename "$f")" "$(wc -c < "$f" | tr -d ' ')" "$(wc -c < "$key.lp" | tr -d ' ')" > "$key.row"
  echo "$(basename "$f") done"
}
export -f one

printf '%s\0' "$@" | xargs -0 -P "$jobs" -n 1 bash -c 'one "$0"'
echo "verified: $(ls "$out"/*.row 2>/dev/null | wc -l) of $#"
