#!/bin/bash
# Score the part of Silesia that no earlier run coded: everything after the first MiB of each file.
#
#   BASE=<base.ncb> ZDICT_SMALL=... ZDICT_LARGE=... [LORAPACK=...] bench/run_unseen.sh <data-dir> <out-dir> [jobs=4]
#
# <data-dir> holds silesia_rest/<name>.rest (each whole file minus its first MiB). This script cuts
# silesia_2ndmib/<name>.2m, the first MiB of each rest (the second MiB of the Silesia file): a sample of fixed
# position, chosen before any result, on which every arm is run with bench/run_fair.sh. On the whole rest this script
# runs the classical compressors, the base model alone and online adaptation with the configuration fixed in advance,
# each output decompressed and compared. Restartable: finished stages are skipped, and a run inside a file keeps a
# checkpoint every 15 minutes, so the PC can be shut down.
# Environment: ARMS (default "online base"; "mixed" is online adaptation with the context model, recurrent base only),
# FIXED (the online setting of the online and mixed arms, rank:mask:lr:every, default 1:7:0.001:8; for the recurrent
# base 2:7:0.003:8, chosen on validation files).
# PPMd needs the full 7-Zip on PATH (7z or 7za; the reduced 7zr has no PPMd). The published numbers were made with
# 7z 24.07, which gives the same size as the 7za 26.04 of the earlier runs on calgary/bib.
set -eu
data=$1; out=$2; jobs=${3:-4}
export LORAPACK=${LORAPACK:-./target/release/lorapack} BASE=${BASE:?set BASE to the base model} LORAPACK_THREADS=1
export FIXED=${FIXED:-1:7:0.001:8} LORAPACK_SHARE_DIR=$out
ARMS=${ARMS:-online base}
export OUT=$out ZDICT_SMALL=${ZDICT_SMALL:?} ZDICT_LARGE=${ZDICT_LARGE:?}
SEVENZ=; for c in 7z 7za; do command -v "$c" >/dev/null 2>&1 && { SEVENZ=$c; break; }; done
[ -n "$SEVENZ" ] || { echo "7-Zip not found" >&2; exit 1; }
export SEVENZ
mkdir -p "$out/classical" "$out/full" "$data/silesia_2ndmib"

for f in "$data"/silesia_rest/*.rest; do
  s="$data/silesia_2ndmib/$(basename "$f" .rest).2m"
  [ -s "$s" ] || head -c 1048576 "$f" > "$s"
done

bytes() { wc -c | tr -d ' '; }
wpath() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else echo "$1"; fi; }
now() { date +%s.%N; }

# the classical compressors, with the column names of bench/results/*.tsv
classical() {
  local f=$1 suite name row tmp
  suite=$(basename "$(dirname "$f")"); name=$(basename "$f"); row="$OUT/classical/${suite}__$name.row"
  [ -s "$row" ] && return 0
  tmp=$(mktemp -d)
  "$SEVENZ" a -t7z -m0=PPMd -mx=9 "$(wpath "$tmp/p.7z")" "$(wpath "$f")" >/dev/null 2>&1 && [ -s "$tmp/p.7z" ] \
    || { echo "FAILED PPMd: $f" >&2; rm -rf "$tmp"; return 1; }
  printf '%s\t%s\t%s' "$suite" "$name" "$(bytes < "$f")" > "$row.tmp"
  printf '\t%s' "$(gzip -9 -c "$f" | bytes)" "$(bzip2 -9 -c "$f" | bytes)" "$(xz -9e -c "$f" | bytes)" \
    "$(zstd --ultra -22 -q -c "$f" | bytes)" "$(zstd --ultra -22 -q -D "$ZDICT_SMALL" -c "$f" | bytes)" \
    "$(zstd --ultra -22 -q -D "$ZDICT_LARGE" -c "$f" | bytes)" "$(brotli -q 11 -w 24 -c "$f" | bytes)" \
    "$(bytes < "$tmp/p.7z")" >> "$row.tmp"
  echo >> "$row.tmp"; mv "$row.tmp" "$row"; rm -rf "$tmp"
  echo "classical $suite/$name done"
}

# <arm> <file>: compress, decompress, compare; <key>.ok holds "bytes <tab> compress s <tab> decompress s".
# The times are those of the run that finished: after an interrupted run, of what was left.
full() {
  local arm=$1 f=$2 key t0 t1 opts
  key="$OUT/full/$(basename "$f" .rest).$arm"
  [ -s "$key.ok" ] && return 0
  case $arm in
    base) opts=(--ranks 0) ;;
    online) opts=(--ranks "" --online "$FIXED") ;;
    mixed) opts=(--ranks "" --mixed "$FIXED") ;;
    *) echo "unknown arm: $arm" >&2; return 1 ;;
  esac
  if [ ! -s "$key.lp" ]; then
    t0=$(now)
    "$LORAPACK" compress "$f" "$key.tmp" --base "$BASE" --batch 256 "${opts[@]}" --checkpoint "$key.ck" \
      --checkpoint-every 900 2> "$key.log" || { echo "FAILED compress: $key" >&2; return 1; }
    mv "$key.tmp" "$key.lp"
    t1=$(now); awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f\n", b - a }' > "$key.time"
  fi
  t0=$(now)
  "$LORAPACK" decompress "$key.lp" "$key.dec" --base "$BASE" --checkpoint "$key.dck" --checkpoint-every 900 \
    2>> "$key.log" && cmp -s "$f" "$key.dec" || { echo "FAILED round trip: $key" >&2; return 1; }
  t1=$(now); rm -f "$key.dec"
  printf '%s\t%s\t%s\n' "$(bytes < "$key.lp")" "$(cat "$key.time")" \
    "$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f", b - a }')" > "$key.ok"
  echo "$arm $(basename "$f") done"
}
export -f bytes wpath now classical full

printf '%s\0' "$data"/silesia_2ndmib/*.2m "$data"/silesia_rest/*.rest | xargs -0 -P 2 -n 1 bash -c 'classical "$0"'
echo "classical compressors done"

# the model runs, largest files first
ls -S "$data"/silesia_rest | sed 's/\.rest$//' | while read -r n; do
  for a in $ARMS; do printf '%s\0%s\0' "$a" "$data/silesia_rest/$n.rest"; done
done | xargs -0 -P "$jobs" -n 2 bash -c 'full "$0" "$1"'
echo "full runs: $(ls "$out"/full/*.ok 2>/dev/null | wc -l) of $(( $(ls "$data"/silesia_rest | wc -l) * $(echo $ARMS | wc -w) )) verified"
