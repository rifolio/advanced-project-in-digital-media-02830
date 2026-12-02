#!/bin/sh
#BSUB -q gpuv100
#BSUB -J kev_eval_base
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "select[gpu32gb]"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=12GB]"
#BSUB -W 04:00
#BSUB -o logs/eval_base_%J.out
#BSUB -e logs/eval_base_%J.err

cd "$HOME/repositories/kev"
export HF_HOME="$HOME/.cache/huggingface"
"$HOME/.local/bin/uv" run --no-sync python -m kev.benchmark --run jaredpalmer/kev-4b --data val.jsonl --device cuda --out runs/baseline-eval-3
