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

cd /zhome/1f/2/223688/repositories/kev
export HF_HOME=/zhome/1f/2/223688/.cache/huggingface
/zhome/1f/2/223688/.local/bin/uv run --no-sync python -m kev.benchmark --run jaredpalmer/kev-4b --data val.jsonl --device cuda --out runs/baseline-eval-3