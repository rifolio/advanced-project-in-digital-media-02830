#!/bin/sh
#BSUB -q gpuv100
#BSUB -J kev_mrbench
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "select[gpu32gb]"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 4:00
#BSUB -o kev_mrbench_%J.out
#BSUB -e kev_mrbench_%J.err

# submit from the repo root: bsub < kev-4b-finetune/eval_mrbench.sh
set -e
UV="$HOME/.local/bin/uv"
KEV="$HOME/repositories/kev"
$UV run --no-project python kev-4b-finetune/to_kev_mrbench.py test
DATA="$PWD/data/kev/mrbench_test.jsonl"
OUT="$PWD/kev-4b-finetune"

cd "$KEV"
export HF_HOME="$HOME/.cache/huggingface"
# kev.benchmark caps the state at 384 tokens for --data, which drops ~40% of MRBench; mine-v2 was trained at 1024
for run in runs/mine-v2 jaredpalmer/kev-4b; do
    name=$(basename "$run")
    $UV run --no-sync python -c "
import sys, kev.benchmark as b, kev.model as m
b.CONTEXT = {**m.training_context(1024), 'truncate': False}
sys.argv = ['kev.benchmark', '--run', '$run', '--data', '$DATA', '--out', '$OUT/mrbench-$name']
b.main()"
done
