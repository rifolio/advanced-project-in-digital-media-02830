# No Spoilers: detector

This is the detector part of our 02830 project. Given a maths conversation between a
student and an AI tutor, it decides whether the tutor's last reply gives away the
answer or helps the student work it out. The browser extension (the other zip) uses
a detector like this one on ChatGPT.

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the packages.

```bash
uv sync
cp .env.example .env
```

Then put your keys in `.env`. Most commands only need `GEMINI_API_KEY`. The other
judges need their own key, and `.env.example` lists which one.

## A quick try

```bash
uv run evaluate.py --limit 50                  # Gemini judge on 50 MRBench test rows
uv run evaluate.py --model gemini jev --limit 50   # two judges side by side
```

It prints accuracy, precision, recall, F1 and latency for each judge.

## What is in the folder

| Path | What it is |
|---|---|
| `config.py` | the list of judges and which model each one uses |
| `judge.py` | the judges and the data loader |
| `evaluate.py` | runs judges on a data split and prints the scores |
| `optimize.py`, `optimize_jev.py` | improve the judge prompt with GEPA |
| `prepare_mrbench.py` | downloads MRBench and builds `data/mrbench.jsonl` |
| `build_gsm8k_data.py` | first training set, made from GSM8K (`data/gsm8k.jsonl`, `data/kev/`) |
| `build_reveal_v2.py` | second training set, made from MathDial and GSM8K (`data/reveal_v2.jsonl`) |
| `shortcut_audit.py` | checks if a dataset can be solved with simple tricks, like spotting the answer number |
| `embed_audit.py`, `embed_audit.ipynb` | checks if text embeddings separate the labels or the model that wrote the reply |
| `label_sample.py` | hand-label a random sample and compare with the automatic labels |
| `data/` | all datasets used in the report |
| `results/` | the prompts we chose and the raw benchmark results |
| `kev-4b-finetune/` | our fine-tuned Kev 4B model, its evaluation and the plot |

## Reproducing the results

The 300-row MRBench benchmark (results in `results/baselines-300/results.jsonl`):

```bash
uv run evaluate.py --model gemini-3.5-flash-lite jev-1.14 laya --split test --limit 300
uv run evaluate.py --model gemini-3.5-flash-lite --program results/v5/program.json --split test --limit 300
```

`results/v5/program.json` is the prompt GEPA found. Any judge name from `config.py`
works with `--model`. Laya needs `uv sync --extra local` first.

The second dataset and its checks:

```bash
uv run build_reveal_v2.py --mathdial 2000 --gsm8k 2000   # calls paid APIs, about $11
uv run shortcut_audit.py data/gsm8k.jsonl data/reveal_v2.jsonl
```

The embedding check (results in `results/embed-audit/`):

```bash
uv sync --extra embed
uv run embed_audit.py --model minilm
uv run embed_audit.py --table
```

The fine-tuned Kev 4B model was trained on the DTU GPU cluster with the
[Kev repository](https://github.com/jaredpalmer/kev). The job file is
`kev-4b-finetune/job.sh`. The trained weights (129 MB) are not in this zip.
The folder has the training config, the training metrics and both evaluation
reports. To redraw the training plot:

```bash
uv run --extra embed python kev-4b-finetune/plot_results.py
```

Other scripts:

```bash
uv run prepare_mrbench.py                   # rebuild data/mrbench.jsonl
uv run build_gsm8k_data.py --limit 200      # first training set, calls paid APIs
uv run optimize.py --val-limit 74 --iterations 5 --reflection-model gemini/gemini-3.5-flash
uv run optimize_jev.py --val-limit 20 --iterations 1 --out runs/jev-gepa
uv run label_sample.py --n 60 --seed 1      # saved to runs/blind_labels.jsonl; q stops, a rerun resumes
```

## Tests

`evaluate.py`, `build_reveal_v2.py`, `shortcut_audit.py` and `embed_audit.py` each take
`--selftest`, which runs a few checks of the scoring code without calling any API.
