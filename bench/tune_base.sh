#!/bin/bash
# Chooses the adapter settings for a base model on validation files. For every file and configuration, `compress`
# prints the size of each candidate to <out>/<config>/<suite>__<file>.log. Restartable: finished logs are skipped.
#
#   BASE=<model> [LORAPACK=...] [CONFIGS="..."] bench/tune_base.sh <file-list> <out-dir> [parallel jobs, default 8]
#
# Configurations: online (the grid of online settings), hybrid[_lrX] (the grid of hybrid settings, the adapter fitted
# with step size X), sent_lrX_rateY (the transmitted adapter fitted with step size X and rate weight Y).
# Summarize with bench/tune_table.py.
set -eu
list=$1; out=$2; jobs=${3:-8}
export LORAPACK=${LORAPACK:-./target/release/lorapack} BASE=${BASE:?set BASE to the base model} LORAPACK_THREADS=1
export OUT=$out

grid() { # ranks masks rates every
  local g= r m lr e
  for r in $1; do for m in $2; do for lr in $3; do for e in $4; do g=${g:+$g,}$r:$m:$lr:$e; done; done; done; done
  echo "$g"
}
export ONLINE=$(grid "1 2" "7 4" "0.0001 0.0003 0.001 0.003 0.01 0.03" 8)
export HYBRID=$(grid 1 7 "0.00003 0.0001 0.0003 0.001 0.003 0.01" "8 32")

default="online hybrid"
for lr in 0.0015 0.005 0.015; do
  for rate in 0.25 1 4; do default="$default sent_lr${lr}_rate${rate}"; done
done

one() { # config file
  local cfg=$1 f=$2 n batch log lr rate
  local -a opts
  log="$OUT/$cfg/$(basename "$(dirname "$f")")__$(basename "$f").log"
  [ -s "$log" ] && return 0
  mkdir -p "$OUT/$cfg"
  case $cfg in
    online) opts=(--ranks "" --online "$ONLINE") ;;
    hybrid*)
      opts=(--ranks 0 --hybrid "$HYBRID" --epochs 8 --rate 1 --qbits 4,5,6)
      [ "$cfg" = hybrid ] || opts+=(--lr "${cfg#hybrid_lr}") ;;
    sent_lr*_rate*)
      lr=${cfg#sent_lr}; lr=${lr%_rate*}; rate=${cfg##*_rate}
      opts=(--ranks 0,1,2 --masks 7 --qbits 4,5,6 --epochs 8 --lr "$lr" --rate "$rate") ;;
    *) echo "unknown configuration $cfg" >&2; return 1 ;;
  esac
  n=$(wc -c < "$f" | tr -d ' ')
  batch=256; [ "$n" -lt 200000 ] && batch=128
  "$LORAPACK" compress "$f" "$log.lp" --base "$BASE" --batch "$batch" "${opts[@]}" 2> "$log.tmp" \
    || { echo "FAILED: $cfg $f" >&2; return 1; }
  rm -f "$log.lp"
  mv "$log.tmp" "$log"
}
export -f one

# one pool over all (configuration, file) pairs, the largest files first
for f in $(tr -d '\r' < "$list"); do
  for cfg in ${CONFIGS:-$default}; do echo "$(wc -c < "$f" | tr -d ' ') $cfg $f"; done
done | sort -s -k1,1nr | cut -d' ' -f2- | xargs -P "$jobs" -n 2 bash -c 'one "$0" "$1"'
echo "done $(date +%H:%M)"
