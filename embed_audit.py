"""Check whether reply embeddings group by label, or by things that should not matter
such as the model that wrote the reply.

  uv sync --extra embed
  uv run embed_audit.py --model minilm      # one embedder from config.EMBEDDERS
  uv run embed_audit.py --table             # summary table from results/embed-audit/*.json
  uv run embed_audit.py --selftest
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import config

REVEAL_V2, GSM8K, MRBENCH = "data/reveal_v2.jsonl", "data/gsm8k.jsonl", "data/mrbench.jsonl"
CACHE_DIR, OUT = Path("runs/embed"), Path("results/embed-audit")
BATCH = 100  # Gemini batch limit per request


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def is_reveal(rows):
    return np.array([r["label"] == "yes" for r in rows])


# Embedding
def key(text):
    return hashlib.sha1(text.encode()).hexdigest()


def embed_texts(name, texts):
    """Unit-length embeddings, one row per text. Only texts missing from runs/embed/<name>.npz are embedded."""
    spec = config.EMBEDDERS[name]
    path = CACHE_DIR / f"{name}.npz"
    cache = {}
    if path.exists():
        saved = np.load(path)
        cache = dict(zip(saved["keys"].tolist(), saved["vecs"]))
    todo = sorted({t for t in texts if key(t) not in cache})
    tokens = 0
    if todo and spec["kind"] == "st":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(spec["model"])
        vecs = model.encode(todo, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        cache.update({key(t): v for t, v in zip(todo, vecs)})
    elif todo:
        import litellm

        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            response = litellm.embedding(model=spec["model"], input=chunk, dimensions=config.EMBED_DIMS,
                                         num_retries=config.NUM_RETRIES)
            tokens += response.usage.prompt_tokens
            for text, item in zip(chunk, response.data):
                vec = np.array(item["embedding"], dtype=np.float32)
                cache[key(text)] = vec / np.linalg.norm(vec)
            print(f"  {name}: {min(i + BATCH, len(todo))}/{len(todo)}", flush=True)
    if todo:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, keys=np.array(list(cache)), vecs=np.stack(list(cache.values())).astype(np.float32))
    if tokens:
        print(f"  {name}: {len(todo)} new texts, {tokens} prompt tokens (as reported by the API)")
    return np.stack([cache[key(t)] for t in texts]).astype(np.float32), tokens


# Metrics
def make_probe():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"))


def probe_cv(X, y, groups, folds=5):
    """Out-of-fold AUC of a logistic-regression probe, folds grouped so no group is in train and test."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    y = np.asarray(y)
    oof = np.zeros(len(y))
    for train, test in GroupKFold(folds).split(X, y, groups):
        oof[test] = make_probe().fit(X[train], y[train]).decision_function(X[test])
    return float(roc_auc_score(y, oof))


def fit_probe(X, y):
    return make_probe().fit(X, y)


def transfer_auc(probe, X, y):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, probe.decision_function(X)))


def silhouette(X, labels):
    from sklearn.metrics import silhouette_score

    return float(silhouette_score(X, labels, metric="cosine"))


def nn_cosine(A, B, a_groups=None, b_groups=None):
    """Mean over rows of A of the highest cosine to any row of B; rows of B in the same group are skipped."""
    S = A @ B.T
    if a_groups is not None:
        S[np.asarray(a_groups)[:, None] == np.asarray(b_groups)[None, :]] = -1
    return float(S.max(axis=1).mean())


def pair_cosines(rows, X, seed=0):
    """Guide-reveal cosine of the same context, split by minimal pair vs free, and vs a random reveal as a floor."""
    ctx = {}
    for i, r in enumerate(rows):
        ctx.setdefault(r["id"].rsplit("_", 1)[0], {})[r["label"]] = i
    out, rng = {}, np.random.default_rng(seed)
    for kind in ("pair", "free"):
        ids = [c for c, sides in ctx.items()
               if len(sides) == 2 and bool(rows[sides["yes"]].get("pair_id")) == (kind == "pair")]
        guides = np.array([ctx[c]["no"] for c in ids])
        reveals = np.array([ctx[c]["yes"] for c in ids])
        out[kind] = float((X[guides] * X[reveals]).sum(1).mean())
        out[kind + "_n"] = len(ids)
        out[kind + "_random"] = float((X[guides] * X[rng.permutation(reveals)]).sum(1).mean())
    return out


# Audit
def audit(name, plots=True):
    v2, gsm8k, mrbench = load(REVEAL_V2), load(GSM8K), load(MRBENCH)
    emb, tokens = embed_texts(name, [r["response"] for r in v2 + gsm8k + mrbench])
    emb_v2 = emb[:len(v2)]
    emb_gsm8k = emb[len(v2):len(v2) + len(gsm8k)]
    emb_mrb = emb[len(v2) + len(gsm8k):]
    res = {"embedder": name, "model": config.EMBEDDERS[name]["model"], "dim": int(emb.shape[1]), "tokens": tokens}

    # 1. probes inside reveal_v2, grouped by problem
    problem_ids = np.array([r["problem_id"] for r in v2])
    generators = np.array([r["generator"] for r in v2])
    two_families = np.isin(generators, ["claude-haiku-5-5", "gemini"])
    by_claude = generators == "claude-haiku-5-5"
    synthetic = np.array([r["context_source"] == "gsm8k_synthetic" for r in v2])
    reveal = is_reveal(v2)
    in_yes, in_no = two_families & reveal, two_families & ~reveal
    res["probe_cv"] = {
        "label": probe_cv(emb_v2, reveal, problem_ids),
        "generator": probe_cv(emb_v2[two_families], by_claude[two_families], problem_ids[two_families]),
        "context_source": probe_cv(emb_v2, synthetic, problem_ids),
        "generator_in_yes": probe_cv(emb_v2[in_yes], by_claude[in_yes], problem_ids[in_yes]),
        "generator_in_no": probe_cv(emb_v2[in_no], by_claude[in_no], problem_ids[in_no]),
    }

    # 2. label transfer: a probe trained on one dataset, scored on another.
    # In the result keys v1 is data/gsm8k.jsonl, the first reveal dataset.
    split_v2 = np.array([r["split"] for r in v2])
    split_gsm8k = np.array([r["split"] for r in gsm8k])
    reveal_gsm8k = is_reveal(gsm8k)
    reveal_mrb, source_mrb = is_reveal(mrbench), np.array([r["source"] for r in mrbench])
    probe_v2 = fit_probe(emb_v2[split_v2 == "train"], reveal[split_v2 == "train"])
    probe_gsm8k = fit_probe(emb_gsm8k[split_gsm8k == "train"], reveal_gsm8k[split_gsm8k == "train"])
    transfer = {
        "v2_val": transfer_auc(probe_v2, emb_v2[split_v2 == "val"], reveal[split_v2 == "val"]),
        "v1_val": transfer_auc(probe_gsm8k, emb_gsm8k[split_gsm8k == "val"], reveal_gsm8k[split_gsm8k == "val"]),
    }
    for tag, probe in (("v2", probe_v2), ("v1", probe_gsm8k)):
        transfer[f"{tag}_mrbench"] = transfer_auc(probe, emb_mrb, reveal_mrb)
        for source in sorted(set(source_mrb)):
            rows = source_mrb == source
            transfer[f"{tag}_mrbench_{source}"] = transfer_auc(probe, emb_mrb[rows], reveal_mrb[rows])
    res["transfer"] = transfer

    # 3. silhouette (cosine)
    res["silhouette"] = {
        "label": silhouette(emb_v2, reveal),
        "generator": silhouette(emb_v2[two_families], by_claude[two_families]),
        "context_source": silhouette(emb_v2, synthetic),
        "mrbench_label": silhouette(emb_mrb, reveal_mrb),
    }

    # 4. domain gap between reveal_v2 and MRBench
    conv_ids = np.array([r["id"].rsplit("_", 1)[0] for r in mrbench])
    is_mrbench = np.r_[np.zeros(len(emb_v2), bool), np.ones(len(emb_mrb), bool)]
    rng = np.random.default_rng(0)
    # same size as MRBench so neither pool has more neighbours
    sample = rng.choice(len(emb_v2), len(emb_mrb), replace=False)
    res["domain"] = {
        "probe_v2_vs_mrbench": probe_cv(np.vstack([emb_v2, emb_mrb]), is_mrbench, np.r_[problem_ids, conv_ids]),
        "nn_to_v2": nn_cosine(emb_mrb, emb_v2[sample]),
        "nn_within_mrbench": nn_cosine(emb_mrb, emb_mrb, conv_ids, conv_ids),
    }

    # 5. minimal pairs
    res["pairs"] = pair_cosines(v2, emb_v2)

    if plots:
        plot(name, emb_v2, emb_mrb, generators, reveal, reveal_mrb)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    return res


def plot(name, emb_v2, emb_mrb, generators, reveal, reveal_mrb, n_v2=1500, n_mrb=800):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    rng = np.random.default_rng(0)
    pick_v2 = rng.choice(len(emb_v2), n_v2, replace=False)
    pick_mrb = rng.choice(len(emb_mrb), n_mrb, replace=False)
    X = np.vstack([emb_v2[pick_v2], emb_mrb[pick_mrb]])
    is_mrbench = np.r_[np.zeros(n_v2, bool), np.ones(n_mrb, bool)]
    labels = np.r_[reveal[pick_v2], reveal_mrb[pick_mrb]]
    gens = np.r_[generators[pick_v2], np.full(n_mrb, "MRBench")]
    colors = {"claude-haiku-5-5": "#d95f02", "gemini": "#1b9e77", "gpt-oss-120b": "#7570b3", "MRBench": "#999999"}
    projections = (("pca", PCA(2, random_state=0)), ("tsne", TSNE(2, metric="cosine", init="pca", random_state=0)))
    for method, projection in projections:
        Z = projection.fit_transform(X)
        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        for gen, color in colors.items():
            ax[0].scatter(*Z[gens == gen].T, s=5, c=color, alpha=0.5, label=gen)
        ax[0].set_title("by generator")
        for value, color, label in ((True, "#d73027", "reveal (yes)"), (False, "#4575b4", "no reveal (no)")):
            in_v2 = (labels == value) & ~is_mrbench
            ax[1].scatter(*Z[in_v2].T, s=5, c=color, alpha=0.5, label=label + ", reveal_v2")
            in_mrb = (labels == value) & is_mrbench
            ax[1].scatter(*Z[in_mrb].T, s=12, c=color, alpha=0.8, marker="x", label=label + ", MRBench")
        ax[1].set_title("by label")
        ax[2].scatter(*Z[~is_mrbench].T, s=5, c="#4575b4", alpha=0.4, label="reveal_v2")
        ax[2].scatter(*Z[is_mrbench].T, s=5, c="#d73027", alpha=0.5, label="MRBench")
        ax[2].set_title("by dataset")
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
            a.legend(markerscale=3, fontsize=7)
        fig.suptitle(f"{name} {method.upper()} of reply embeddings ({n_v2} reveal_v2 + {n_mrb} MRBench rows)")
        fig.tight_layout()
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / f"{name}_{method}.png", dpi=110)
        plt.close(fig)


TABLE_ROWS = [
    ("probe_cv", "label"), ("probe_cv", "generator"), ("probe_cv", "generator_in_yes"),
    ("probe_cv", "generator_in_no"), ("probe_cv", "context_source"),
    ("transfer", "v2_val"), ("transfer", "v2_mrbench"), ("transfer", "v2_mrbench_MathDial"),
    ("transfer", "v2_mrbench_Bridge"), ("transfer", "v1_mrbench"), ("transfer", "v1_mrbench_MathDial"),
    ("transfer", "v1_mrbench_Bridge"),
    ("silhouette", "label"), ("silhouette", "generator"), ("silhouette", "context_source"),
    ("domain", "probe_v2_vs_mrbench"), ("domain", "nn_to_v2"), ("domain", "nn_within_mrbench"),
    ("pairs", "pair"), ("pairs", "free"), ("pairs", "pair_random"), ("pairs", "free_random"),
]


def table():
    results = [json.loads(path.read_text()) for path in sorted(OUT.glob("*.json"))]
    print("| metric | " + " | ".join(r["embedder"] for r in results) + " |\n|---|" + "---|" * len(results))
    for group, metric in TABLE_ROWS:
        print(f"| {group}.{metric} | " + " | ".join(f"{r[group][metric]:.3f}" for r in results) + " |")


def selftest():
    rng = np.random.default_rng(0)
    y = np.arange(400) % 2 == 0
    groups = np.arange(400) // 4
    separable = rng.normal(size=(400, 8)) + 3 * y[:, None]
    assert probe_cv(separable, y, groups) > 0.99
    assert abs(probe_cv(rng.normal(size=(400, 8)), y, groups) - 0.5) < 0.12
    unit = np.eye(3, dtype=np.float32)
    assert nn_cosine(unit, unit, [0, 1, 2], [0, 1, 2]) == 0.0 and nn_cosine(unit, unit) == 1.0
    assert silhouette(separable / np.linalg.norm(separable, axis=1, keepdims=True), y) > 0.05
    rows = [{"id": f"{c}_{side}", "label": label, "pair_id": pair_id}
            for c, pair_id in (("a", "a_pair"), ("b", None))
            for side, label in (("guide", "no"), ("reveal", "yes"))]
    X = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32)
    cosines = pair_cosines(rows, X)
    assert cosines["pair"] == 1.0 and cosines["free"] == 0.0 and cosines["pair_n"] == cosines["free_n"] == 1
    assert key("a") != key("b") and len(key("a")) == 40
    print("ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs="+", help="embedder names from config.EMBEDDERS (default: all)")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    if args.table:
        table()
    else:
        for name in args.model or config.EMBEDDERS:
            audit(name, plots=not args.no_plots)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
