#!/bin/bash
# Online adaptation (adapters learned while coding, not transmitted) on one suite.
#
#   BASE=base.ncb [LORAPACK=...] [ONLINE_CFGS="rank:mask:lr:every,..."] bench/bench_online.sh <suite-dir> <out.tsv>
#
# The FIRST configuration is the one fixed in advance (chosen on validation data: rank 1, all layers, lr 1e-3, Adam step
# every 8 bytes); the others form a small grid that is evaluated on the test files and is therefore test-selected: the
# per-file best over the grid is optimistic and must be reported as such. One TSV row per file:
#   suite file raw base_only online_1 ... online_N ok
# `ok` is the byte-for-byte round trip of the smallest candidate.
set -u -o pipefail
dir=$1; out=$2
bin=${LORAPACK:-./target/release/lorapack}
[ -x "$bin" ] || { [ -x "$bin.exe" ] && bin="$bin.exe"; }
[ -x "$bin" ] || { echo "lorapack binary not found (set LORAPACK)" >&2; exit 1; }
: "${BASE:?set BASE to the base model}"
cfgs=${ONLINE_CFGS:-1:7:0.001:8,1:7:0.0003:8,1:7:0.003:8,1:4:0.003:8}
n_cfg=$(echo "$cfgs" | tr ',' '\n' | wc -l | tr -d ' ')
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
hdr="suite\tfile\traw\tbase_only"
for i in $(seq 1 "$n_cfg"); do hdr="$hdr\tonline_$i"; done
printf "$hdr\tok\tt_compress\n" > "$out"
shard_i=${SHARD_I:-0}; shard_n=${SHARD_N:-1}   # SHARD_I/SHARD_N: process every shard_n-th file (compression here is single-threaded)
idx=0
for f in "$dir"/*; do
  idx=$((idx + 1))
  [ $((idx % shard_n)) -eq "$shard_i" ] || continue
  rm -f "$tmp/c" "$tmp/d" "$tmp/log"
  n=$(wc -c < "$f" | tr -d ' ')
  ok=ok
  s=$(date +%s)
  "$bin" compress "$f" "$tmp/c" --base "$BASE" --ranks 0 --online "$cfgs" 2> "$tmp/log" || ok=FAIL
  t=$(( $(date +%s) - s ))
  "$bin" decompress "$tmp/c" "$tmp/d" --base "$BASE" 2>/dev/null || ok=FAIL
  cmp -s "$f" "$tmp/d" || ok=FAIL
  base=$(grep -o "candidate base only: [0-9]*" "$tmp/log" | grep -o "[0-9]*$")
  row="$(basename "$dir")\t$(basename "$f")\t$n\t${base:-0}"
  while read -r sz; do row="$row\t$sz"; done < <(grep "candidate online" "$tmp/log" | sed -E 's/.*: ([0-9]+) bytes$/\1/')
  printf "$row\t$ok\t$t\n" >> "$out"
  tail -1 "$out"
done
