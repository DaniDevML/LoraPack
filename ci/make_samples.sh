#!/bin/bash
# Encode one file per mode with the released base model (run once, on one machine).
set -eu
bin=$(ls target/release/lorapack target/release/lorapack.exe 2>/dev/null | head -1)
model=$(ls ci-model/*.ncb | head -1)
mkdir -p ci-out
"$bin" compress src/pred.rs   ci-out/base.ncz     --base "$model" --ranks 0
"$bin" compress README.md     ci-out/adapters.ncz --base "$model" --ranks 1 --masks 7 --qbits 5 --epochs 3 --seed 0
"$bin" compress src/codec.rs  ci-out/online.ncz   --base "$model" --ranks "" --online 1:7:0.001:8
ls -l ci-out
