"""Optimise the judge prompt with GEPA. Defaults are tiny (about one iteration).

  uv run optimize.py
  uv run optimize.py --val-limit 74 --iterations 5 --reflection-model gemini/gemini-3.5-flash
"""

import argparse
from pathlib import Path

import dspy

import config
from judge import JevJudge, LayaJudge, load, make_judge, metric

MINIBATCH = 3
DEFAULT_NO_WEIGHT = 1.2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help=f"judge name or model string (default {config.JUDGE_MODEL})")
    parser.add_argument("--program", help="saved program.json to refine instead of starting from the baseline")
    parser.add_argument("--reflection-model", help=f"default {config.REFLECTION_MODEL}")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--threads", type=int, default=config.NUM_THREADS)
    parser.add_argument(
        "--no-weight",
        type=float,
        default=DEFAULT_NO_WEIGHT,
        help="score multiplier for correct non-reveal decisions (default %(default)s)",
    )
    parser.add_argument("--out", default="runs/gepa")
    args = parser.parse_args()

    judge = make_judge(args.model, args.program)
    if isinstance(judge, (JevJudge, LayaJudge)):
        raise SystemExit("GEPA only optimises LLM judges, not Jev, Kev or Laya (use optimize_jev.py for Jev)")
    train = load("train", args.train_limit)
    val = load("val", args.val_limit)

    def precision_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        result = metric(gold, pred, trace, pred_name, pred_trace)
        if result.score and gold.label == "no":
            result.score *= args.no_weight
        return result

    # rough GEPA budget: one val run at the start, then two minibatches and a val run per iteration
    budget = len(val) + args.iterations * (2 * MINIBATCH + len(val))
    print(f"train={len(train)} val={len(val)} max_metric_calls={budget}")

    gepa = dspy.GEPA(
        metric=precision_metric,
        reflection_lm=config.reflection_lm(args.reflection_model),
        max_metric_calls=budget,
        reflection_minibatch_size=MINIBATCH,
        use_merge=False,
        num_threads=args.threads,
        track_stats=True,
        log_dir=args.out,
    )
    optimized = gepa.compile(judge, trainset=train, valset=val)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    optimized.save(f"{args.out}/program.json")
    print("\nOptimised instructions:\n")
    print(optimized.predict.signature.instructions)
    print(f"\nSaved to {args.out}/program.json")


if __name__ == "__main__":
    main()
