"""How much labelled data does a cheap head need to catch the generalist?

`build_baselines.py` scores a zero-shot LLM against one probe trained on 800 examples,
which is a single point on a curve and therefore easy to argue with. This produces the
curve: probe accuracy against training-set size, on the same evaluation items, with the
LLM's zero-shot score as a horizontal line.

That turns "is the LLM better?" into the question a practitioner actually has: **how many
labels would I have to collect before the thing that costs nothing to run wins?**

    ollama serve            # only needed by build_baselines.py, not by this script
    uv run python build_learning_curve.py
"""

import json
import time
from pathlib import Path
from typing import NamedTuple, TypedDict

import numpy as np
from datasets import Dataset, load_dataset
from jaxtyping import Float, Int
from loguru import logger
from vectormesh import VectorCache, Vectorizer
from vectormesh.data.vectorizers import detect_device

EMBEDDER = "ibm-granite/granite-embedding-small-english-r2"
MAX_TOKENS = 512
DIM = 384
CACHE_DIR = Path(__file__).resolve().parents[2] / "artefacts"
OUT = Path(__file__).parent / "data" / "learning_curve.json"

N_EVAL = 200
IMDB_CHARS, SCOTUS_CHARS = 1200, 6000
IMDB_SIZES = [100, 400, 1600, 6400]
SCOTUS_SIZES = [100, 400, 1600, 4800]
LAMBDAS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]


class RidgeFit(NamedTuple):
    """A fitted ridge probe: one weight column per class, the bias in the last row."""

    weights: Float[np.ndarray, "dim_plus_bias classes"]
    classes: Int[np.ndarray, " classes"]


class ProbeResult(NamedTuple):
    accuracy: float
    ridge_penalty: float


class CurvePoint(TypedDict):
    n: int
    acc: float
    std: float


class CurveResult(TypedDict):
    points: list[CurvePoint]
    n_eval: int
    majority: float


def embed(
    tag: str, texts: list[str], labels: list[int]
) -> Float[np.ndarray, "documents dim"]:
    """Encode with the course's own Vectorizer, then mean-pool chunks and L2-normalise.

    Normalising matters more than it looks: these embeddings have norm ~15, and an
    unnormalised ridge fit on them scores several points worse.
    """
    encoder = Vectorizer(
        model_name=EMBEDDER,
        col_name="embed",
        input_col="text",
        max_length=MAX_TOKENS,
        device=detect_device(),
    )
    documents = Dataset.from_dict({"text": texts, "label": labels})
    cache = VectorCache.get_or_create(
        CACHE_DIR, tag, encoder, documents, remove_columns=["text"]
    )
    chunks_per_document = cache.dataset.with_format("numpy")["embed"]
    embeddings = np.stack(
        [
            np.asarray(chunks, dtype="float64").reshape(-1, DIM).mean(0)
            for chunks in chunks_per_document
        ]
    )
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def ridge_fit(
    embeddings: Float[np.ndarray, "documents dim"],
    labels: Int[np.ndarray, " documents"],
    ridge_penalty: float,
) -> RidgeFit:
    with_bias = np.c_[embeddings, np.ones(len(embeddings))]
    classes = np.unique(labels)
    onehot_targets = (labels[:, None] == classes[None, :]).astype(float)
    weights = np.linalg.solve(
        with_bias.T @ with_bias + ridge_penalty * np.eye(with_bias.shape[1]),
        with_bias.T @ onehot_targets,
    )
    return RidgeFit(weights, classes)


def ridge_score(
    fit: RidgeFit,
    embeddings: Float[np.ndarray, "documents dim"],
    labels: Int[np.ndarray, " documents"],
) -> float:
    with_bias = np.c_[embeddings, np.ones(len(embeddings))]
    predictions = fit.classes[np.argmax(with_bias @ fit.weights, 1)]
    return float((predictions == labels).mean())


def probe_at(
    train_embeddings: Float[np.ndarray, "train_documents dim"],
    train_labels: Int[np.ndarray, " train_documents"],
    eval_embeddings: Float[np.ndarray, "eval_documents dim"],
    eval_labels: Int[np.ndarray, " eval_documents"],
    n_examples: int,
    seed: int = 0,
) -> ProbeResult:
    """Fit on `n_examples` examples, choosing the ridge penalty on a held-out slice of the train set."""
    rng = np.random.default_rng(seed)
    sample_indices = rng.permutation(len(train_embeddings))[:n_examples]
    n_fit = max(20, int(0.8 * n_examples))
    fit_indices, valid_indices = sample_indices[:n_fit], sample_indices[n_fit:]
    best_valid_accuracy, best_penalty = -1.0, LAMBDAS[0]
    for ridge_penalty in LAMBDAS:
        fit = ridge_fit(
            train_embeddings[fit_indices], train_labels[fit_indices], ridge_penalty
        )
        valid_accuracy = ridge_score(
            fit, train_embeddings[valid_indices], train_labels[valid_indices]
        )
        if valid_accuracy > best_valid_accuracy:
            best_valid_accuracy, best_penalty = valid_accuracy, ridge_penalty
    # refit on all n_examples with the winning penalty
    fit = ridge_fit(
        train_embeddings[sample_indices], train_labels[sample_indices], best_penalty
    )
    return ProbeResult(ridge_score(fit, eval_embeddings, eval_labels), best_penalty)


def curve(
    name: str,
    train_texts: list[str],
    train_labels: list[int],
    eval_texts: list[str],
    eval_labels: list[int],
    sizes: list[int],
) -> CurveResult:
    start_time = time.time()
    train_embeddings = embed(f"{name}_curve_train", train_texts, train_labels)
    eval_embeddings = embed(f"{name}_eval", eval_texts, eval_labels)
    train_label_array = np.asarray(train_labels)
    eval_label_array = np.asarray(eval_labels)
    logger.info(
        f"[{name}] embedded {len(train_embeddings)} + {len(eval_embeddings)} "
        f"in {time.time() - start_time:.0f}s"
    )

    points: list[CurvePoint] = []
    for n_examples in sizes:
        if n_examples > len(train_embeddings):
            continue
        seed_accuracies = [
            probe_at(
                train_embeddings,
                train_label_array,
                eval_embeddings,
                eval_label_array,
                n_examples,
                seed=seed,
            ).accuracy
            for seed in (0, 1, 2)
        ]
        points.append(
            {
                "n": n_examples,
                "acc": float(np.mean(seed_accuracies)),
                "std": float(np.std(seed_accuracies)),
            }
        )
        logger.info(
            f"[{name}] n={n_examples:5d}  "
            f"probe {np.mean(seed_accuracies):.4f} +- {np.std(seed_accuracies):.4f}"
        )
    return {
        "points": points,
        "n_eval": len(eval_label_array),
        "majority": float(max(np.bincount(eval_label_array) / len(eval_label_array))),
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {"embedder": EMBEDDER, "max_tokens": MAX_TOKENS}

    imdb = load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=0)
    imdb_rows = imdb.select(range(N_EVAL + max(IMDB_SIZES)))
    imdb_texts = [row["text"][:IMDB_CHARS] for row in imdb_rows]
    imdb_labels = [int(row["label"]) for row in imdb_rows]
    results["imdb"] = curve(
        "imdb",
        imdb_texts[N_EVAL:],
        imdb_labels[N_EVAL:],
        imdb_texts[:N_EVAL],
        imdb_labels[:N_EVAL],
        IMDB_SIZES,
    )

    scotus_train = load_dataset("coastalcph/lex_glue", "scotus", split="train").shuffle(
        seed=0
    )
    scotus_test = load_dataset("coastalcph/lex_glue", "scotus", split="test").shuffle(
        seed=0
    )
    n_scotus_train = min(max(SCOTUS_SIZES), len(scotus_train))
    train_rows = scotus_train.select(range(n_scotus_train))
    eval_rows = scotus_test.select(range(N_EVAL))
    results["scotus"] = curve(
        "scotus",
        [row["text"][:SCOTUS_CHARS] for row in train_rows],
        [int(row["label"]) for row in train_rows],
        [row["text"][:SCOTUS_CHARS] for row in eval_rows],
        [int(row["label"]) for row in eval_rows],
        SCOTUS_SIZES,
    )

    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    logger.info(f"wrote {OUT}")


if __name__ == "__main__":
    main()
