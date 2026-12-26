#!/bin/bash
# Scores the base models of one or more training seeds, without adapters: every test file is compressed, decoded and
# compared, and the ideal code length on the validation split is measured with `lorapack eval`.
#
#   bench/score_seeds.sh <test-dir> <val-dir> <out-dir> <name>=<model>...
#
# <test-dir> and <val-dir> hold one directory per suite. calgary/pic (a copy of canterbury/ptt5) is skipped.
# Environment: LORAPACK (binary), JOBS (parallel processes, default 3).
# <out-dir>/<name>/<suite>__<file>.row : suite, file, raw bytes, compressed bytes, ok or FAIL
# <out-dir>/<name>/val_<suite>.txt     : output of `lorapack eval` on that validation directory
# Run the same command again to continue: finished rows are kept.
set -eu -o pipefail
test=$1; val=$2; out=$3; shift 3
bin=${LORAPACK:-./target/release/lorapack}
[ -x "$bin" ] || bin="$bin.exe"
jobs=${JOBS:-3}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

one() { # "name=model" file
  local name=${1%%=*} model=${1#*=} f=$2 suite file row d ok=ok
  suite=$(basename "$(dirname "$f")"); file=$(basename "$f")
  row="$out/$name/${suite}__$file.row"
  [ -s "$row" ] && return 0
  local args="--ranks 0"
  case $model in *.q8) args="--blocks 1" ;; esac
  d=$(mktemp -d "$tmp/XXXXXX")
  "$bin" compress "$f" "$d/c" --base "$model" $args 2>/dev/null || ok=FAIL
  "$bin" decompress "$d/c" "$d/d" --base "$model" 2>/dev/null || ok=FAIL
  cmp -s "$f" "$d/d" || ok=FAIL
  printf '%s\t%s\t%d\t%d\t%s\n' "$suite" "$file" "$(wc -c < "$f")" "$(wc -c < "$d/c")" "$ok" > "$d/row"
  mv "$d/row" "$row"
  rm -rf "$d"
  if [ "$ok" != ok ]; then echo "FAIL $name $f" >&2; fi
}

evalval() { # "name=model" suite-dir
  local name=${1%%=*} model=${1#*=} to
  to="$out/$name/val_$(basename "$2").txt"
  [ -s "$to" ] && return 0
  "$bin" eval "$2" --base "$model" > "$to.part" 2>&1 && mv "$to.part" "$to"
}
export -f one evalval
export bin out tmp

for m in "$@"; do mkdir -p "$out/${m%%=*}"; done

# largest files first; each file is coded with every model before the next one
find "$test" -type f ! -path '*/calgary/pic' -printf '%s\t%p\n' | sort -rn | cut -f2- |
  while IFS= read -r f; do for m in "$@"; do printf '%s\0%s\0' "$m" "$f"; done; done |
  xargs -0 -P "$jobs" -n 2 bash -c 'one "$0" "$1"'

for m in "$@"; do for d in "$val"/*; do printf '%s\0%s\0' "$m" "$d"; done; done |
  xargs -0 -P "$jobs" -n 2 bash -c 'evalval "$0" "$1"'

for m in "$@"; do
  name=${m%%=*}
  printf '%s: %d files, %d failures\n' "$name" "$(cat "$out/$name"/*.row | wc -l)" "$(cat "$out/$name"/*.row | grep -c 'FAIL$' || true)"
done
