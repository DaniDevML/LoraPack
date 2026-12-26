#!/bin/bash
# Two further training seeds (43, 44) of each base model compared in the paper (MLP, GRU, int8 MLP), with the
# settings of the original seed-42 runs, one after another on the GPU.
#
#   bench/run_seeds.sh <data-root> <out-dir>
#
# <data-root> holds the featurized corpus (gpu/train, gpu/val, gpu/valsub). The PC can be shut down at any time:
# run the same command again and it continues from the last checkpoint (at most 10 minutes of work are lost) and
# skips the finished runs. Progress is in <out-dir>/<name>.log.
set -u
data=$1; out=$2
mkdir -p "$out"
if [ -f "$out/lock" ] && kill -0 "$(cat "$out/lock")" 2>/dev/null; then echo "already running (pid $(cat "$out/lock"))" >&2; exit 1; fi
echo $$ > "$out/lock"
trap 'rm -f "$out/lock"' EXIT

run() { # name, trainer arguments
  local name=$1; shift
  if grep -q "^final validation" "$out/$name.log" 2>/dev/null; then echo "$name: already done"; return 0; fi
  echo "$name: starting $(date)"
  python -u "$@" >> "$out/$name.log" 2>&1 || { echo "$name: FAILED, see $out/$name.log" >&2; exit 1; }
  grep "^final validation" "$out/$name.log" | tail -n 1
  rm -f "$out/$name".*.ckpt.npz   # the optimizer state of a finished run is not needed again
}

for s in 43 44; do
  run mlp_s$s tools/gpu_train.py --train "$data/gpu/train" --val "$data/gpu/val" --out "$out/mlp_s$s.ncb" \
    --h 768 --steps 100000 --batch 512 --lr 3e-3 --seed $s
done
for s in 43 44; do
  run gru_s$s tools/gpu_train_gru.py --train "$data/gpu/train" --val "$data/gpu/valsub" --out "$out/gru_s$s.ncg" \
    --h 432 --steps 14000 --batch 128 --T 64 --lr 3e-3 --seed $s
done
for s in 43 44; do
  run int8_s$s tools/qat_train.py --train "$data/gpu/train" --val "$data/gpu/valsub" --out "$out/int8_s$s" \
    --h 3072 --lr 1.5e-3 --steps 435649 --time-budget 33000 --seed $s --resume
done
echo "all seeds done $(date)"
