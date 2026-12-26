#!/bin/bash
# Encode one file per mode with the released base model (run once, on one machine) and record the SHA-256 of each
# original, so that other machines can check their decoded output without depending on their checkout's line endings.
set -eu
bin=$(ls target/release/lorapack target/release/lorapack.exe 2>/dev/null | head -1)
model=$(ls ci-model/*.ncb | head -1)
mkdir -p ci-out
"$bin" compress src/pred.rs   ci-out/base.ncz     --base "$model" --ranks 0
# the searched input travels with the samples, so that other machines can repeat the search on the same bytes
cp README.md ci-out/adapters.input
"$bin" compress ci-out/adapters.input ci-out/adapters.ncz --base "$model" --ranks 1,2 --masks 4,7 --qbits 5 --epochs 3 --seed 0
"$bin" compress src/codec.rs  ci-out/online.ncz   --base "$model" --ranks "" --online 1:7:0.001:8
# the hybrid mode, with the rate term: a sent adapter that keeps adapting
cp src/train.rs ci-out/hybrid.input
"$bin" compress ci-out/hybrid.input ci-out/hybrid.ncz --base "$model" --ranks 1 --masks 7 --qbits 5 --epochs 3 --rate 1 --hybrid 1:7:0.001:8
[ "$(od -An -tu1 -j3 -N1 ci-out/hybrid.ncz | tr -d ' ')" = 4 ] || { echo "the hybrid sample is not a hybrid file" >&2; exit 1; }
: > ci-out/SHA256SUMS
for pair in base:src/pred.rs adapters:README.md online:src/codec.rs hybrid:src/train.rs; do
  echo "${pair%%:*} $(sha256sum "${pair#*:}" | cut -d' ' -f1)" >> ci-out/SHA256SUMS
done
ls -l ci-out
