#!/bin/bash
# Decode the samples made by ci/make_samples.sh (possibly on another machine, another CPU architecture) and compare
# the SHA-256 of each output with the original's, recorded by the encoding machine.
set -eu
bin=$(ls target/release/lorapack target/release/lorapack.exe 2>/dev/null | head -1)
model=$(ls ci-model/*.ncb | head -1)
sha() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
fail=0
while read -r name want; do
  "$bin" decompress "ci-out/$name.ncz" "ci-out/$name.out" --base "$model"
  got=$(sha "ci-out/$name.out")
  if [ "$got" = "$want" ]; then echo "OK   $name"; else echo "FAIL $name (got $got, want $want)"; fail=1; fi
done < ci-out/SHA256SUMS
# The adapter search must give the same bytes on every machine, whatever its core count: repeat it and compare.
"$bin" compress ci-out/adapters.input ci-out/adapters.again --base "$model" --ranks 1,2 --masks 4,7 --qbits 5 --epochs 3 --seed 0
if cmp -s ci-out/adapters.ncz ci-out/adapters.again; then echo "OK   adapter search: same bytes"; else echo "FAIL adapter search: different bytes"; fail=1; fi
"$bin" compress ci-out/hybrid.input ci-out/hybrid.again --base "$model" --ranks 1 --masks 7 --qbits 5 --epochs 3 --rate 1 --hybrid 1:7:0.001:8
if cmp -s ci-out/hybrid.ncz ci-out/hybrid.again; then echo "OK   rate-aware fit and hybrid: same bytes"; else echo "FAIL hybrid: different bytes"; fail=1; fi
exit $fail
