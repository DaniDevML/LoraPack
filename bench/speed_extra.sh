#!/bin/bash
# Two slower speed measurements, three runs each, appended to the log of bench/speed.sh:
# online adaptation on the 1 MB text file, and the int8 model on a binary file (one thread, 512 blocks).
#
#   BASE=base.ncb INT8=int8.ncq bench/speed_extra.sh <text-file> <binary-file> <log>
set -u -o pipefail
text=$1; bin_file=$2; log=$3
bin=${LORAPACK:-./target/release/lorapack}
[ -x "$bin" ] || bin="$bin.exe"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

once() {    # <label> <run> <file> <model> <compress args> <decompress args>
  local label=$1 i=$2 f=$3 model=$4 s e d n
  n=$(wc -c < "$f" | tr -d ' ')
  s=$(date +%s.%N)
  "$bin" compress "$f" "$tmp/c" --base "$model" $5 >/dev/null 2>&1 || { echo "$label: compress failed" >&2; return 1; }
  e=$(date +%s.%N)
  "$bin" decompress "$tmp/c" "$tmp/d" --base "$model" $6 >/dev/null 2>&1 || { echo "$label: decompress failed" >&2; return 1; }
  d=$(date +%s.%N)
  cmp -s "$f" "$tmp/d" || { echo "$label: round trip differs" >&2; return 1; }
  awk -v l="$label" -v i="$i" -v n="$n" -v c="$(wc -c < "$tmp/c")" -v s="$s" -v e="$e" -v d="$d" \
    'BEGIN{printf "%s\t%d\t%d\t%.2f\t%.2f\t%.1f\t%.1f\n", l, i, c, e-s, d-e, n/1024/(e-s), n/1024/(d-e)}' | tee -a "$log"
}

echo "# below: $(basename "$text") online (compress also codes the base-only candidate), then $(basename "$bin_file")" >> "$log"
for i in 1 2 3; do
  once "mlp_online_1core" $i "$text" "$BASE" "--ranks 0 --online 1:7:0.001:8" ""
done
for i in 1 2 3; do
  once "int8_1core_512blocks_binary" $i "$bin_file" "$INT8" "--blocks 512" ""
done
