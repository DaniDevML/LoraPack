#!/bin/bash
# Run `lorapack study` on many files side by side, one core each. Restartable: a file whose row exists is skipped,
# so the PC can be shut down and the same command run again. A file that was interrupted keeps its finished fits and
# candidates in <rows-dir>/<suite>__<file>.cache and resumes from them; the directory belongs to one set of options.
#
#   bench/study.sh <rows-dir> <jobs> <file-list> <study options...>
#
# <file-list> names one input file per line. <rows-dir>/<suite>__<file>.row holds the TSV line of each finished file
# (suite = parent directory). Options for every file are given on the command line; --batch is added by file size
# (128 below 200,000 bytes, else 256). Environment: LORAPACK (binary), BASE (base model, required).
# The jobs share one copy of the recurrent base's weights in the processor's cache: the model file is mapped, and the
# floating-point weights go through a file in <rows-dir> (LORAPACK_SHARE_DIR). Without this they are limited by main
# memory, and eight of them do little more than one.
set -u
rows=$1; jobs=$2; list=$3; shift 3
export LORAPACK=${LORAPACK:-./target/release/lorapack} BASE=${BASE:?set BASE to the base model} LORAPACK_THREADS=1
export ROWS=$rows OPTS="$*"
mkdir -p "$rows"
export LORAPACK_SHARE_DIR=$rows

one() {
  local f=$1 key n batch row
  key="$(basename "$(dirname "$f")")__$(basename "$f")"
  [ -s "$ROWS/$key.row" ] && return 0
  n=$(wc -c < "$f" | tr -d ' ')
  batch=256; [ "$n" -lt 200000 ] && batch=128
  # shellcheck disable=SC2086
  row=$("$LORAPACK" study "$f" --base "$BASE" --batch "$batch" --cache "$ROWS/$key.cache" $OPTS) \
    || { echo "FAILED: $key" >&2; return 1; }
  printf '%s\t%s\n' "$(basename "$(dirname "$f")")" "$row" > "$ROWS/$key.tmp" && mv "$ROWS/$key.tmp" "$ROWS/$key.row"
  rm -rf "$ROWS/$key.cache"
  echo "$key done"
}
export -f one

# largest files first, so that the jobs finish together
while IFS= read -r f; do printf '%s\t%s\n' "$(wc -c < "$f" | tr -d ' ')" "$f"; done < "$list" \
  | sort -rn | cut -f2- | tr '\n' '\0' | xargs -0 -P "$jobs" -n 1 bash -c 'one "$0"'
echo "rows: $(ls "$rows"/*.row 2>/dev/null | wc -l) of $(wc -l < "$list"), failures: $(grep -l 'FAIL' "$rows"/*.row 2>/dev/null | wc -l)"
