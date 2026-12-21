#!/bin/bash
# Benchmark Lorapack against standard compressors on one suite (a directory of files).
#
#   bench/bench.sh <suite-dir> <out.tsv>
#
# Environment:
#   BASE         base model (required)
#   ZDICT_SMALL  zstd dictionary, default size (optional)
#   ZDICT_LARGE  zstd dictionary, same size as the base model (optional)
#   LP_SEARCH    "full" (adapter search, settings depend on file size; default) or "base" (no adapters)
#
# One line per file: sizes in bytes of each compressor's output, Lorapack with adapters ("lp_best"), and Lorapack
# base-model-only ("lp_base", taken from the candidate list of the same run), plus timings. Every Lorapack output is
# decompressed and compared byte-for-byte (ok / FAIL). The adapter-search settings depend only on file size and were
# fixed on the validation set.
set -u
dir=$1; out=$2
bin=./target/release/lorapack.exe
tmp=$(mktemp -d)
search=${LP_SEARCH:-full}
printf "suite\tfile\traw\tgzip\tbzip2\txz\tzstd\tzstd_dict_small\tzstd_dict_large\tbrotli\tlp_base\tlp_best\tok\tt_compress\tt_decompress\n" > "$out"

for f in "$dir"/*; do
  n=$(wc -c <"$f")
  g=$(gzip -9 -c "$f" | wc -c)
  b=$(bzip2 -9 -c "$f" | wc -c)
  x=$(xz -9e -c "$f" | wc -c)
  z=$(zstd -19 --ultra -q -c "$f" | wc -c)
  zs=0; zl=0
  [ -n "${ZDICT_SMALL:-}" ] && zs=$(zstd -19 --ultra -q -D "$ZDICT_SMALL" -c "$f" | wc -c)
  [ -n "${ZDICT_LARGE:-}" ] && zl=$(zstd -19 --ultra -q -D "$ZDICT_LARGE" -c "$f" | wc -c)
  br=$(brotli -q 11 -w 24 -c "$f" | wc -c)

  # adapter-search settings by file size (fixed on the validation set; rank 0 = base model only, always a candidate)
  if [ "$search" = base ]; then args="--ranks 0"
  elif [ "$n" -lt 200000 ]; then args="--ranks 0,1,2 --masks 4,7 --qbits 4,5,6 --epochs 15 --batch 128"
  elif [ "$n" -lt 600000 ]; then args="--ranks 0,1,2 --masks 4,7 --qbits 4,5,6 --epochs 10 --batch 256"
  else args="--ranks 0,1 --masks 7 --qbits 4,5,6 --epochs 10 --batch 256"; fi

  s=$(date +%s.%N)
  $bin compress "$f" "$tmp/c" --base "$BASE" $args 2> "$tmp/log"
  m=$(date +%s.%N)
  $bin decompress "$tmp/c" "$tmp/d" --base "$BASE" 2>/dev/null
  e=$(date +%s.%N)
  c=$(wc -c <"$tmp/c")
  lb=$(grep -o "candidate base only: [0-9]*" "$tmp/log" | grep -o "[0-9]*$")
  [ -z "$lb" ] && lb=$c   # --ranks 0 always lists it; empty file or raw fallback
  if cmp -s "$f" "$tmp/d"; then ok=ok; else ok=FAIL; fi
  printf "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%.1f\t%.2f\n" "$(basename "$dir")" "$(basename "$f")" \
    $n $g $b $x $z $zs $zl $br $lb $c $ok $(awk -v a=$m -v b=$s "BEGIN{print a-b}") $(awk -v a=$e -v b=$m "BEGIN{print a-b}") >> "$out"
  tail -1 "$out"
done
rm -rf "$tmp"
