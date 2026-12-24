#!/bin/bash
# CPU coding speed of the three base models on one 1,000,000-byte file, each configuration three times.
#
#   BASE=base.ncb GRU=gru.ncg INT8=int8.ncq bench/speed.sh <file> <log>
#
# Times are those printed by lorapack and include loading the model. KB = 1024 bytes. Run it on an otherwise idle machine,
# or state in the log what else was running (NOTE="...").
set -u -o pipefail
f=$1; log=$2
bin=${LORAPACK:-./target/release/lorapack}
[ -x "$bin" ] || bin="$bin.exe"
: "${BASE:?}" "${GRU:?}" "${INT8:?}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
n=$(wc -c < "$f" | tr -d ' ')

# speed <label> <model> <extra compress args> <extra decompress args>
speed() {
  local label=$1 model=$2 cargs=$3 dargs=$4 i s
  for i in 1 2 3; do
    s=$(date +%s.%N)
    "$bin" compress "$f" "$tmp/c" --base "$model" $cargs >/dev/null 2>&1 || { echo "$label: compress failed" >&2; exit 1; }
    local e; e=$(date +%s.%N)
    "$bin" decompress "$tmp/c" "$tmp/d" --base "$model" $dargs >/dev/null 2>&1 || { echo "$label: decompress failed" >&2; exit 1; }
    local d; d=$(date +%s.%N)
    cmp -s "$f" "$tmp/d" || { echo "$label: round trip differs" >&2; exit 1; }
    awk -v l="$label" -v i="$i" -v n="$n" -v c="$(wc -c < "$tmp/c")" -v s="$s" -v e="$e" -v d="$d" \
      'BEGIN{printf "%s\t%d\t%d\t%.2f\t%.2f\t%.1f\t%.1f\n", l, i, c, e-s, d-e, n/1024/(e-s), n/1024/(d-e)}' | tee -a "$log"
  done
}

{
  echo "# $(date -u +%Y-%m-%dT%H:%MZ)  file: $(basename "$f"), $n bytes, sha256 $(sha256sum "$f" | cut -c1-16)"
  echo "# models (sha256): mlp $(sha256sum "$BASE" | cut -c1-16)  gru $(sha256sum "$GRU" | cut -c1-16)  int8 $(sha256sum "$INT8" | cut -c1-16)"
  echo "# note: ${NOTE:-none}"
  printf "config\trun\tcompressed\tt_enc_s\tt_dec_s\tenc_KB_s\tdec_KB_s\n"
} > "$log"

speed "mlp_1core" "$BASE" "--ranks 0" ""
speed "int8_1core_1block" "$INT8" "--blocks 1" ""
LORAPACK_NO_AVX2=1 speed "int8_1core_1block_portable" "$INT8" "--blocks 1" ""
speed "int8_12threads_256blocks" "$INT8" "--blocks 256 --threads 12" "--threads 12"
speed "int8_6threads_256blocks" "$INT8" "--blocks 256 --threads 6" "--threads 6"
speed "gru_1core" "$GRU" "--ranks 0" ""
