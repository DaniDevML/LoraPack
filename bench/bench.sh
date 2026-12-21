#!/bin/bash
# Benchmark Lorapack against standard compressors on one suite (a directory of files).
#
#   bench/bench.sh <suite-dir> <out.tsv>
#
# Environment:
#   BASE         base model (required)
#   LORAPACK     path of the lorapack binary (default: ./target/release/lorapack, or lorapack.exe on Windows)
#   ZDICT_SMALL  zstd dictionary, default size (optional)
#   ZDICT_LARGE  zstd dictionary, same size as the first base model (optional)
#   LP_SEARCH    "full" (adapter search, settings depend on file size; default) or "base" (no adapters)
#   SEED         seed offset of the adapter search (default 0)
#   BASELINES    "all" (default) or "none" to skip the non-Lorapack compressors (for repeated Lorapack runs)
#
# One line per file: sizes in bytes of each compressor's output and of Lorapack with adapters ("lp_best"), plus
#   lp_base          the base model alone, capped by the raw-storage candidate (min(base-only, raw))
#   lp_base_uncapped the base-only candidate as produced, which can exceed the input on unfamiliar data
# and timings. Every Lorapack output is decompressed and compared byte-for-byte (ok / FAIL). The adapter-search
# settings depend only on file size and were fixed on the validation set. The optional 7z PPMd baseline is
# recorded as 0 when 7-Zip is not installed. Archive-based baselines include their container overhead.
set -u -o pipefail
dir=$1; out=$2
bin=${LORAPACK:-./target/release/lorapack}
[ -x "$bin" ] || { [ -x "$bin.exe" ] && bin="$bin.exe"; }
[ -x "$bin" ] || { echo "lorapack binary not found (set LORAPACK)" >&2; exit 1; }
: "${BASE:?set BASE to the base model}"
search=${LP_SEARCH:-full}
seed=${SEED:-0}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
die() { echo "bench.sh: $*" >&2; exit 1; }

# size in bytes of a command's stdout; a failing command is an error, not a size of 0
bsize() { local n; n=$("$@" | wc -c) || return 1; echo "$n" | tr -d ' '; }
fsize() { wc -c < "$1" | tr -d ' '; }
# native Windows programs (7zr.exe) need Windows paths; elsewhere the path is used as is
wpath() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else echo "$1"; fi; }

sevenz=""; for c in 7zr 7z 7za; do command -v "$c" >/dev/null 2>&1 && { sevenz=$c; break; }; done

printf "suite\tfile\traw\tgzip\tbzip2\txz\tzstd\tzstd_dict_small\tzstd_dict_large\tbrotli\tppmd\tlp_base\tlp_base_uncapped\tlp_best\tok\tt_compress\tt_decompress\n" > "$out"

for f in "$dir"/*; do
  rm -f "$tmp/c" "$tmp/d" "$tmp/log" "$tmp/p.7z"
  n=$(fsize "$f")
  g=0; b=0; x=0; z=0; zs=0; zl=0; br=0; pp=0
  if [ "${BASELINES:-all}" != none ]; then
    g=$(bsize gzip -9 -c "$f") || die "gzip failed on $f"
    b=$(bsize bzip2 -9 -c "$f") || die "bzip2 failed on $f"
    x=$(bsize xz -9e -c "$f") || die "xz failed on $f"
    z=$(bsize zstd --ultra -22 -q -c "$f") || die "zstd failed on $f"
    [ -n "${ZDICT_SMALL:-}" ] && { zs=$(bsize zstd --ultra -22 -q -D "$ZDICT_SMALL" -c "$f") || die "zstd dict failed"; }
    [ -n "${ZDICT_LARGE:-}" ] && { zl=$(bsize zstd --ultra -22 -q -D "$ZDICT_LARGE" -c "$f") || die "zstd dict failed"; }
    br=$(bsize brotli -q 11 -w 24 -c "$f") || die "brotli failed on $f"
    if [ -n "$sevenz" ]; then
      "$sevenz" a -t7z -m0=PPMd -mx=9 "$(wpath "$tmp/p.7z")" "$(wpath "$f")" >/dev/null 2>&1 || die "7z failed on $f"
      pp=$(fsize "$tmp/p.7z")
    fi
  fi

  # adapter-search settings by file size (fixed on the validation set; rank 0 = base model only, always a candidate)
  if [ "$search" = base ]; then args="--ranks 0"
  elif [ "$n" -lt 200000 ]; then args="--ranks 0,1,2 --masks 4,7 --qbits 4,5,6 --epochs 15 --batch 128"
  elif [ "$n" -lt 600000 ]; then args="--ranks 0,1,2 --masks 4,7 --qbits 4,5,6 --epochs 10 --batch 256"
  else args="--ranks 0,1 --masks 7 --qbits 4,5,6 --epochs 10 --batch 256"; fi

  ok=ok
  s=$(date +%s.%N)
  "$bin" compress "$f" "$tmp/c" --base "$BASE" $args --seed "$seed" 2> "$tmp/log" || ok=FAIL
  m=$(date +%s.%N)
  "$bin" decompress "$tmp/c" "$tmp/d" --base "$BASE" 2>/dev/null || ok=FAIL
  e=$(date +%s.%N)
  [ -f "$tmp/c" ] && [ -f "$tmp/d" ] || ok=FAIL
  cmp -s "$f" "$tmp/d" || ok=FAIL
  c=0; [ -f "$tmp/c" ] && c=$(fsize "$tmp/c")
  lbu=$(grep -o "candidate base only: [0-9]*" "$tmp/log" | grep -o "[0-9]*$")
  raw=$(grep -o "candidate raw: [0-9]*" "$tmp/log" | grep -o "[0-9]*$")
  [ -n "$lbu" ] || lbu=$c
  [ -n "$raw" ] || raw=$c
  lb=$lbu; [ "$raw" -lt "$lb" ] && lb=$raw
  printf "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%.1f\t%.2f\n" "$(basename "$dir")" "$(basename "$f")" \
    "$n" "$g" "$b" "$x" "$z" "$zs" "$zl" "$br" "$pp" "$lb" "$lbu" "$c" "$ok" \
    "$(awk -v a="$m" -v b="$s" 'BEGIN{print a-b}')" "$(awk -v a="$e" -v b="$m" 'BEGIN{print a-b}')" >> "$out"
  tail -1 "$out"
done
