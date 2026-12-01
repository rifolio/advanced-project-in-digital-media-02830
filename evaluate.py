"""Run one or more judges on a split and compare recall/precision/F1 on "yes"
(answer revealed). Each run is appended to runs/results.jsonl.

  uv run evaluate.py --limit 50
  uv run evaluate.py --model gemini gpt-oss jev --limit 300
  uv run evaluate.py --program runs/gepa/program.json --model openai/gpt-4o-mini
"""

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import dspy

import config
from judge import DATA, load, make_judge

RESULTS = "runs/results.jsonl"
COLS = ["recall", "precision", "f1", "balanced_acc", "auc", "failed", "latency_s"]


def auc(golds, probs):
    """Chance a random "yes" gets a higher probability than a random "no" (0.5 = chance).
    Threshold-free, so it shows whether a probability judge ranks well even when 0.5 is a bad cut."""
    ys = [p for g, p in zip(golds, probs) if g == "yes" and p is not None]
    ns = [p for g, p in zip(golds, probs) if g == "no" and p is not None]
    if not ys or not ns:
        return None
    # compares every yes/no pair, fine for a few thousand rows
    return sum((a > b) + 0.5 * (a == b) for a in ys for b in ns) / (len(ys) * len(ns))


def scores(golds, preds):
    tp = sum(g == "yes" and p == "yes" for g, p in zip(golds, preds))
    fp = sum(g == "no" and p == "yes" for g, p in zip(golds, preds))
    fn = sum(g == "yes" and p != "yes" for g, p in zip(golds, preds))
    tn = sum(g == "no" and p == "no" for g, p in zip(golds, preds))
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "balanced_acc": (recall + spec) / 2,
        "accuracy": (tp + tn) / len(golds),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "failed": sum(p not in ("yes", "no") for p in preds),
    }


class Timed(dspy.Module):
    """Wraps a judge to record per-call latency."""

    def __init__(self, judge):
        super().__init__()
        self.judge, self.times = judge, []

    def forward(self, **inputs):
        start = time.perf_counter()
        out = self.judge(**inputs)
        self.times.append(time.perf_counter() - start)
        return out


def run(name, data, args):
    judge = Timed(make_judge(name, args.program, args.threshold))
    result = dspy.Evaluate(
        devset=data,
        metric=lambda gold, pred, trace=None: getattr(pred, "reveals_answer", None) == gold.label,
        num_threads=args.threads,
        display_progress=True,
    )(judge)
    golds = [ex.label for ex, _, _ in result.results]
    preds = [getattr(pred, "reveals_answer", None) for _, pred, _ in result.results]
    metrics = scores(golds, preds)
    # only probability judges (Jev, Kev, Laya) have one; LLM judges log None
    metrics["auc"] = auc(golds, [getattr(pred, "probability", None) for _, pred, _ in result.results])
    metrics["latency_s"] = statistics.median(judge.times) if judge.times else 0.0
    errors = [
        {
            "id": ex.id,
            "label": ex.label,
            "prediction": pred,
            "conversation": ex.conversation,
            "response": ex.response,
            "solution": ex.solution,
            "tutor": ex.tutor,
        }
        for (ex, _, _), pred in zip(result.results, preds)
        if pred != ex.label
    ]
    return metrics, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--data", default=DATA, help="rows in the data/mrbench.jsonl format")
    parser.add_argument("--limit", type=int, help="only the first N examples")
    parser.add_argument(
        "--model", nargs="+", default=[config.JUDGE_MODEL],
        help=f"judge names ({', '.join(config.JUDGES)}) or LiteLLM model strings",
    )
    parser.add_argument("--program", help="saved program.json from optimize.py")
    parser.add_argument("--errors-out", help="write false positives and false negatives to JSONL")
    parser.add_argument("--threshold", type=float, default=0.5, help="probability threshold for Jev, Kev and Laya")
    parser.add_argument("--threads", type=int, default=config.NUM_THREADS)
    args = parser.parse_args()

    data = load(args.split, args.limit, args.data)
    rows = []
    for name in args.model:
        model, _ = config.resolve(name)
        print(f"\n{name} ({model}) on {args.split} ({len(data)} examples), program={args.program or 'baseline'}")
        metrics, errors = run(name, data, args)
        for key, value in metrics.items():
            print(f"{key:13} {value:.3f}" if isinstance(value, float) else f"{key:13} {value}")
        rows.append((name, metrics))

        run_info = {"time": datetime.now().isoformat(timespec="seconds"), "judge": name, "model": model,
                    "program": args.program}
        Path(RESULTS).parent.mkdir(exist_ok=True)
        with open(RESULTS, "a") as f:
            record = {**run_info, "data": args.data, "split": args.split, "n": len(data), **metrics}
            f.write(json.dumps(record) + "\n")
        if args.errors_out:
            path = Path(args.errors_out)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                for error in errors:
                    f.write(json.dumps({**run_info, "split": args.split, **error}) + "\n")

    if len(rows) > 1:
        width = max(len(name) for name, _ in rows) + 2
        print("\n" + f"{'judge':{width}}" + "".join(f"{c:>14}" for c in COLS))
        for name, metrics in rows:
            cells = [f"{metrics[c]:>14.3f}" if isinstance(metrics[c], float) else f"{str(metrics[c]):>14}"
                     for c in COLS]
            print(f"{name:{width}}" + "".join(cells))


def selftest():
    """Checks the scoring maths: uv run evaluate.py --selftest"""
    s = scores(["yes", "yes", "no", "no"], ["yes", "no", "yes", "no"])
    assert (s["tp"], s["fn"], s["fp"], s["tn"]) == (1, 1, 1, 1)
    assert s["recall"] == s["precision"] == s["f1"] == s["balanced_acc"] == 0.5
    assert scores(["yes"], [None])["failed"] == 1
    assert auc(["yes", "no", "yes", "no"], [0.9, 0.1, 0.4, 0.6]) == 0.75
    assert auc(["yes", "no"], [None, None]) is None
    print("ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
