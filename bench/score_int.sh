#!/bin/bash
# Codes every file of a test tree with an integer base model (int8 or integer recurrent) as a single block, decodes it,
# compares the result with the original, and writes one row per file.
#
#   bench/score_int.sh <test-dir> <model> <out.tsv> [parallel jobs, default 4]
#
# Columns: suite (the parent directory), file, raw bytes, compressed bytes (the whole output file), ok or FAIL.
set -eu -o pipefail
test=$1; model=$2; out=$3; jobs=${4:-4}
bin=${LORAPACK:-./target/release/lorapack}
[ -x "$bin" ] || bin="$bin.exe"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

one() {
  local f=$1 d ok=ok
  d=$(mktemp -d "$tmp/XXXXXX")
  "$bin" compress "$f" "$d/c" --base "$model" --blocks 1 2>/dev/null || ok=FAIL
  "$bin" decompress "$d/c" "$d/d" --base "$model" 2>/dev/null || ok=FAIL
  cmp -s "$f" "$d/d" || ok=FAIL
  printf '%s\t%s\t%d\t%d\t%s\n' "$(basename "$(dirname "$f")")" "$(basename "$f")" "$(wc -c < "$f")" "$(wc -c < "$d/c")" "$ok" > "$d/row"
}
export -f one
export bin model tmp

# largest files first, so that the jobs finish together
find "$test" -type f -printf '%s\t%p\n' | sort -rn | cut -f2- | tr '\n' '\0' | xargs -0 -P "$jobs" -n 1 bash -c 'one "$0"'
{ printf 'suite\tfile\traw\tcompressed\tok\n'; cat "$tmp"/*/row | LC_ALL=C sort; } > "$out"
echo "$(($(wc -l < "$out") - 1)) files, $(grep -c 'FAIL$' "$out" || true) failures"
