#!/bin/sh
#BSUB -q gpuv100
#BSUB -J kev_ft
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "select[gpu32gb]"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 12:00
#BSUB -o logs/kev_%J.out
#BSUB -e logs/kev_%J.err

# run from a clone of github.com/jaredpalmer/kev
cd "$HOME/repositories/kev"
export HF_HOME="$HOME/.cache/huggingface"
"$HOME/.local/bin/uv" run --no-sync python -m kev.train \
    --data train.jsonl --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b \
    --weights_dtype bf16 --dtype bf16 --max_state 1024 \
    --epochs 2 --lr 2e-5 --batch 1 --accum 8 --checkpointing 1 \
    --device cuda --out runs/mine-v2
