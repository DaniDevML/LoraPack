#!/bin/bash
# Benchmark Lorapack against standard compressors on a directory of files.
#
#   bench/bench.sh <base.ncb> <test-dir> [zstd-dictionary] -- [lorapack compress args]
#
# Every Lorapack output is decompressed and compared byte-for-byte; a mismatch is
# reported as FAIL. Sizes are in bytes. Nothing here is tuned per file.
set -u
base=$1; dir=$2; shift 2
zdict=""
if [ "${1:-}" != "--" ] && [ $# -gt 0 ]; then zdict=$1; shift; fi
[ "${1:-}" = "--" ] && shift
bin=./target/release/lorapack.exe
tmp=$(mktemp -d)

printf "%-14s %9s %9s %9s %9s %9s %9s %9s %6s\n" file raw gzip-9 bzip2-9 xz-9e zstd-19 zstd+dict lorapack check
t_raw=0; t_gz=0; t_bz=0; t_xz=0; t_zs=0; t_zd=0; t_lp=0; fails=0
for f in "$dir"/*; do
  n=$(wc -c <"$f")
  g=$(gzip -9 -c "$f" | wc -c)
  b=$(bzip2 -9 -c "$f" | wc -c)
  x=$(xz -9e -c "$f" | wc -c)
  z=$(zstd -19 --ultra -q -c "$f" | wc -c)
  if [ -n "$zdict" ]; then zd=$(zstd -19 --ultra -q -D "$zdict" -c "$f" | wc -c); else zd=0; fi
  s=$(date +%s.%N)
  $bin compress "$f" "$tmp/c" --base "$base" "$@" 2>/dev/null
  m=$(date +%s.%N)
  $bin decompress "$tmp/c" "$tmp/d" --base "$base" 2>/dev/null
  e=$(date +%s.%N)
  c=$(wc -c <"$tmp/c")
  if cmp -s "$f" "$tmp/d"; then ok=ok; else ok=FAIL; fails=$((fails+1)); fi
  printf "%-14s %9d %9d %9d %9d %9d %9d %9d %6s   (compress %.1fs, decompress %.2fs)\n" \
    "$(basename "$f")" $n $g $b $x $z $zd $c $ok $(awk -v a=$m -v b=$s "BEGIN{print a-b}") $(awk -v a=$e -v b=$m "BEGIN{print a-b}")
  t_raw=$((t_raw+n)); t_gz=$((t_gz+g)); t_bz=$((t_bz+b)); t_xz=$((t_xz+x)); t_zs=$((t_zs+z)); t_zd=$((t_zd+zd)); t_lp=$((t_lp+c))
done
printf "%-14s %9d %9d %9d %9d %9d %9d %9d\n" TOTAL $t_raw $t_gz $t_bz $t_xz $t_zs $t_zd $t_lp
echo "roundtrip failures: $fails"
rm -rf "$tmp"
