#!/bin/bash
# Download the released base model and check its SHA-256 against bench/results/base_sha256.txt.
set -eu
mkdir -p ci-model
gh release download "${MODEL_TAG:-base-v1}" --pattern "${MODEL_FILE:-lorapack_base_h768.ncb}" --dir ci-model --repo "${GITHUB_REPOSITORY:-DaniDevML/LoraPack}" --clobber
want=$(tr -d ' \r\n' < bench/results/base_sha256.txt)
got=$( (sha256sum ci-model/*.ncb 2>/dev/null || shasum -a 256 ci-model/*.ncb) | cut -d' ' -f1)
[ "$got" = "$want" ] || { echo "model SHA-256 mismatch: got $got, want $want" >&2; exit 1; }
echo "model ok: $got"
