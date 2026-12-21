#!/bin/bash
# Decode the samples made by ci/make_samples.sh (possibly on another machine) and compare with the originals.
set -eu
bin=$(ls target/release/lorapack target/release/lorapack.exe 2>/dev/null | head -1)
model=$(ls ci-model/*.ncb | head -1)
fail=0
for pair in base:src/pred.rs adapters:README.md online:src/codec.rs; do
  name=${pair%%:*}; src=${pair#*:}
  "$bin" decompress "ci-out/$name.ncz" "ci-out/$name.out" --base "$model"
  if cmp -s "$src" "ci-out/$name.out"; then echo "OK   $name"; else echo "FAIL $name"; fail=1; fi
done
exit $fail
