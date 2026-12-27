#!/bin/bash
# zstd with a shared dictionary, on every file of a test directory: suite, file, size with the small and the large one.
#
#   ZDICT_SMALL=... ZDICT_LARGE=... bench/dict_sizes.sh <test-dir> <out.tsv>
#
# The dictionaries of the recurrent base were trained on eight of its training shards, spread over all of them
# (zstd 1.5.7, -B65536; --maxdict 112640 with the defaults of --train-fastcover, and --maxdict 6016360, the size of the model,
# with --train-fastcover=d=8,f=26,k=256, k chosen among 256, 512 and 2048 by the total on the validation files. With the
# default hash table (f=20) the large dictionary stops at 1.47 MB).
set -eu
test=$1; out=$2
: "${ZDICT_SMALL:?}" "${ZDICT_LARGE:?}"
size() { zstd --ultra -22 -q -D "$1" -c "$2" | wc -c | tr -d ' '; }
printf 'suite\tfile\tzstd_dict_small\tzstd_dict_large\n' > "$out.tmp"
for f in "$test"/*/*; do
  printf '%s\t%s\t%s\t%s\n' "$(basename "$(dirname "$f")")" "$(basename "$f")" \
    "$(size "$ZDICT_SMALL" "$f")" "$(size "$ZDICT_LARGE" "$f")" >> "$out.tmp"
done
mv "$out.tmp" "$out"
