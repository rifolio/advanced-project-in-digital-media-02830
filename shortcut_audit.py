"""How far simple cues get on reveal data, without understanding the reply.

Checks whether the reply contains the answer number or a new number, whether it ends
with "?", its length, giveaway openers and a bag-of-words model. Values near 0.5 mean
the cue tells you nothing.

  uv run shortcut_audit.py data/gsm8k.jsonl data/reveal_v2.jsonl
  uv run shortcut_audit.py --selftest
"""

import argparse
import json
import math
import re
import sys
from collections import Counter

from evaluate import scores
from build_gsm8k_data import has_number

MRBENCH = "data/mrbench.jsonl"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def auc(golds, probs):
    """Rank AUC, O(n log n), ties count half. Same meaning as evaluate.auc."""
    pairs = sorted(zip(probs, golds))
    n_yes = sum(g == "yes" for g in golds)
    n_no = len(golds) - n_yes
    if not n_yes or not n_no:
        return None
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += (i + j + 1) / 2 * sum(g == "yes" for _, g in pairs[i:j])
        i = j
    return (rank_sum - n_yes * (n_yes + 1) / 2) / (n_yes * n_no)


def numbers_in(text):
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", text)))


def answer_of(row):
    """The final answer. reveal_v2 rows store it; gsm8k.jsonl and MRBench rows only have
    it as the last number of the solution."""
    if row.get("answer"):
        return row["answer"]
    found = re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", row.get("solution", "")))
    return found[-1] if found else None


def is_yes(row):
    return row["label"] == "yes"


def balanced_acc(rows, predict):
    return scores([r["label"] for r in rows], [predict(r) for r in rows])["balanced_acc"]


def length_auc(rows):
    """Longer reply = more likely a reveal."""
    return auc([r["label"] for r in rows], [len(r["response"]) for r in rows])


# Rules that predict the label from one cue
def number_rule(row):
    answer = answer_of(row)
    return "yes" if answer and has_number(row["response"], answer) else "no"


def new_number_rule(row):
    """'yes iff the reply has a number the conversation does not', needs no solution."""
    return "yes" if numbers_in(row["response"]) - numbers_in(row["conversation"]) else "no"


def question_rule(row):
    return "no" if row["response"].rstrip().endswith("?") else "yes"


# Bag-of-words model
def tokens(text):
    words = re.findall(r"[a-z]+|\d+", text.lower())
    return set(words) | {a + " " + b for a, b in zip(words, words[1:])}


def train_nb(rows, target):
    """Binary-feature naive Bayes, one class vs the rest. Returns token -> log-odds and the prior."""
    pos, neg = Counter(), Counter()
    n_pos = n_neg = 0
    for r in rows:
        if target(r):
            pos.update(tokens(r["response"]))
            n_pos += 1
        else:
            neg.update(tokens(r["response"]))
            n_neg += 1
    vocab = {t for t, n in (pos + neg).items() if n >= 2}
    weights = {t: math.log((pos[t] + 1) / (n_pos + 2)) - math.log((neg[t] + 1) / (n_neg + 2)) for t in vocab}
    return weights, math.log((n_pos + 1) / (n_neg + 1))


def nb_auc(train, test, target):
    if not train or not test:
        return None
    weights, prior = train_nb(train, target)
    probs = [prior + sum(weights.get(t, 0.0) for t in tokens(r["response"])) for r in test]
    return auc(["yes" if target(r) else "no" for r in test], probs)


def opener(row):
    return " ".join(row["response"].split()[:2])


def openers(rows):
    """First two words that appear 5+ times and sit 90%+ on one label."""
    counts = Counter(opener(r) for r in rows)
    yes = Counter(opener(r) for r in rows if is_yes(r))
    return [(o, n, yes[o] / n) for o, n in counts.most_common()
            if n >= 5 and max(yes[o], n - yes[o]) / n >= 0.9]


def fmt(x):
    return "   -  " if x is None else f"{x:6.3f}"


def table(rows, mrbench):
    """One line per slice: rows, yes share, number rule, ?-rule, length AUC, BoW AUC (val), BoW -> MRBench."""
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    print(f"  {'slice':26}{'rows':>6}{'yes':>6}{'number':>7}{'new#':>7}{'ends?':>7}{'len':>7}{'bow':>7}{'bow>MRB':>8}")
    slices = [("all", lambda r: True),
              ("train", lambda r: r["split"] == "train"),
              ("val", lambda r: r["split"] == "val")]
    for key in ("tutor", "context_source", "length"):
        values = sorted({str(r.get(key)) for r in rows})
        if 1 < len(values) <= 6:
            slices += [(f"{key}={v}", lambda r, k=key, v=v: str(r.get(k)) == v) for v in values]
    for name, keep in slices:
        sub = [r for r in rows if keep(r)]
        sub_train, sub_val = [r for r in train if keep(r)], [r for r in val if keep(r)]
        bow = nb_auc(sub_train, sub_val, is_yes)
        transfer = nb_auc(sub_train, mrbench, is_yes) if name in ("all", "train") or "=" in name else None
        yes_share = sum(map(is_yes, sub)) / len(sub)
        rules = "".join(fmt(balanced_acc(sub, rule)) for rule in (number_rule, new_number_rule, question_rule))
        print(f"  {name:26}{len(sub):6}{yes_share:6.2f}{rules} {fmt(length_auc(sub))}{fmt(bow)} {fmt(transfer)}")


def audit(rows, mrbench=None):
    if mrbench is None:
        mrbench = read_jsonl(MRBENCH)
    print("\nshortcut audit (balanced accuracy for rules, AUC for length and bag-of-words; 0.5 = no signal)")
    print("  number: 'yes iff the reply has the final answer'; new#: 'yes iff it has a number not in the chat'; "
          "ends?: 'no iff it ends with ?'; len: longer = yes; bow: naive Bayes train->val; "
          "bow>MRB: same model on all MRBench rows")
    table(rows, mrbench)
    generators = sorted({r.get("tutor") for r in rows})
    if len(generators) > 1:
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "val"]
        aucs = [f"{g} {fmt(nb_auc(train, val, lambda r, g=g: r.get('tutor') == g)).strip()}" for g in generators]
        print("  generator from words (one vs rest, train->val AUC): " + ", ".join(aucs))
    weights, _ = train_nb(rows, is_yes)
    ranked = sorted(weights, key=weights.get)
    print("  words most tied to yes: " + ", ".join(f"'{t}'" for t in ranked[::-1][:15]))
    print("  words most tied to no:  " + ", ".join(f"'{t}'" for t in ranked[:15]))
    giveaways = [f"'{o}' x{n} ({share:.0%} yes)" for o, n, share in openers(rows)[:12]]
    print("  openers that give away the label: " + (", ".join(giveaways) or "none"))


def mrbench_rules(mrbench):
    print("\nMRBench reference (all labelled rows, and by source)")
    sources = sorted({r["source"] for r in mrbench})
    groups = [("all", mrbench)] + [(s, [r for r in mrbench if r["source"] == s]) for s in sources]
    for name, sub in groups:
        yes_share = sum(map(is_yes, sub)) / len(sub)
        print(f"  {name:10} rows {len(sub):5}  yes {yes_share:.2f}  number {balanced_acc(sub, number_rule):.3f}  "
              f"new# {balanced_acc(sub, new_number_rule):.3f}  ends? {balanced_acc(sub, question_rule):.3f}  "
              f"len {length_auc(sub):.3f}")


def selftest():
    assert auc(["yes", "no", "yes", "no"], [0.9, 0.1, 0.4, 0.6]) == 0.75
    assert auc(["yes", "no"], [1, 1]) == 0.5 and auc(["yes"], [1]) is None
    assert answer_of({"solution": "so 30+60 = 90 presents.\n 90"}) == "90"
    assert answer_of({"solution": "Not Available"}) is None
    assert number_rule({"response": "It is 1,200.", "answer": "1200"}) == "yes"
    assert new_number_rule({"response": "so 12 and 7", "conversation": "7 apples"}) == "yes"
    assert new_number_rule({"response": "check the 7", "conversation": "7 apples"}) == "no"
    examples = [("the answer is 5", "yes"), ("what next?", "no")] * 3
    rows = [{"response": text, "label": label} for text, label in examples]
    assert nb_auc(rows, rows, is_yes) == 1.0
    print("ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    mrbench = read_jsonl(MRBENCH)
    for path in args.files:
        print(f"\n=== {path}")
        audit(read_jsonl(path), mrbench)
    mrbench_rules(mrbench)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
