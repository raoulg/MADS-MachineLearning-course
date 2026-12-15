"""Generate `data/baselines.json`: the generalist against a trained head, on two datasets.

A zero-shot accuracy on its own is not a result. This produces the baseline it has to beat
— a linear probe on cached embeddings — on the *same items*, plus the wall-clock cost of
each, so `01_generalist_and_head` can report a comparison instead of a number.

Two datasets on purpose:

- **IMDB** — short reviews, binary. The easy case, where a cheap head should be competitive.
- **SCOTUS** (LexGLUE) — Supreme Court opinions, 13 issue areas, median opinion far longer
  than any context window here. The hard case, and the one lesson 4 built a head for.

    ollama serve
    uv run python build_baselines.py
"""

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import requests
from datasets import Dataset, load_dataset
from jaxtyping import Float, Int
from loguru import logger
from scotus import AREAS
from vectormesh import VectorCache, Vectorizer
from vectormesh.data.vectorizers import detect_device

MODEL = "qwen3.6:35b"
URL = "http://localhost:11434/api/generate"
EMBEDDER = "ibm-granite/granite-embedding-small-english-r2"  # the encoder lesson 4 uses
MAX_TOKENS = 512
CACHE_DIR = Path(__file__).resolve().parents[2] / "artefacts"
OUT = Path(__file__).parent / "data" / "baselines.json"

N_EVAL = 200
N_TRAIN = 800
IMDB_CHARS = 1200
SCOTUS_CHARS = 6000

SCOTUS_AREAS = AREAS
SCOTUS_MENU = "\n".join(f"{i + 1}. {area}" for i, area in enumerate(SCOTUS_AREAS))


class DatasetResult(TypedDict):
    """What `data/baselines.json` holds per dataset: the probe and the LLM on the same items."""

    n_eval: int
    n_train: int
    n_classes: int
    majority: float
    probe_acc: float
    embed_seconds: float
    probe_fit_seconds: float
    llm_acc: float
    llm_parsed: int
    llm_seconds: float
    llm_raw_sample: list[str]
    areas: NotRequired[tuple[str, ...]]


def ask(prompt: str, n_predict: int) -> str:
    response = requests.post(
        URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"num_predict": n_predict, "temperature": 0.0},
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def probe(
    train_embeddings: Float[np.ndarray, "train_documents dim"],
    train_labels: Int[np.ndarray, " train_documents"],
    eval_embeddings: Float[np.ndarray, "eval_documents dim"],
    eval_labels: Int[np.ndarray, " eval_documents"],
    ridge_penalty: float = 1e-2,
) -> float:
    """Closed-form ridge on one-hot targets. Deterministic, and a second to fit."""
    train_with_bias = np.c_[train_embeddings, np.ones(len(train_embeddings))]
    eval_with_bias = np.c_[eval_embeddings, np.ones(len(eval_embeddings))]
    classes = np.unique(train_labels)
    onehot_targets = (train_labels[:, None] == classes[None, :]).astype(float)
    weights = np.linalg.solve(
        train_with_bias.T @ train_with_bias
        + ridge_penalty * np.eye(train_with_bias.shape[1]),
        train_with_bias.T @ onehot_targets,
    )
    predictions = classes[np.argmax(eval_with_bias @ weights, 1)]
    return float((predictions == eval_labels).mean())


def embed(
    tag: str, texts: list[str], labels: list[int]
) -> Float[np.ndarray, "documents dim"]:
    """Encode with the course's own Vectorizer, cached on disk like every other lesson.

    A document longer than the 512-token window becomes several chunks, so the cache
    column is (chunks, dim) per row. Mean-pool over the chunk axis -- lesson 4's
    `MeanAggregator`, the simplest thing that turns a document into one vector. Lesson 4
    shows that masked and attention aggregation do better; this is a baseline, not the
    best head anyone could build.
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
    return np.stack(
        [
            np.asarray(chunks, dtype="float64").reshape(-1, 384).mean(0)
            for chunks in chunks_per_document
        ]
    )


def run(
    name: str,
    train_texts: list[str],
    train_labels: list[int],
    eval_texts: list[str],
    eval_labels: list[int],
    make_prompt: Callable[[str], str],
    parse_answer: Callable[[str], int | None],
    n_predict: int,
) -> DatasetResult:
    logger.info(f"[{name}] embedding {len(train_texts) + len(eval_texts)} documents")
    start_time = time.time()
    train_embeddings = embed(f"{name}_train", train_texts, train_labels)
    eval_embeddings = embed(f"{name}_eval", eval_texts, eval_labels)
    embed_seconds = time.time() - start_time

    start_time = time.time()
    probe_accuracy = probe(
        train_embeddings,
        np.asarray(train_labels),
        eval_embeddings,
        np.asarray(eval_labels),
    )
    probe_seconds = time.time() - start_time

    logger.info(
        f"[{name}] probe {probe_accuracy:.4f}  "
        f"(embed {embed_seconds:.0f}s, fit {probe_seconds:.2f}s)"
    )

    start_time = time.time()
    llm_predictions: list[int | None] = []
    llm_answers: list[str] = []
    for i, text in enumerate(eval_texts):
        answer = ask(make_prompt(text), n_predict)
        llm_answers.append(answer)
        llm_predictions.append(parse_answer(answer))
        if (i + 1) % 50 == 0:
            logger.info(
                f"[{name}] llm {i + 1}/{len(eval_texts)}  "
                f"({time.time() - start_time:.0f}s)"
            )
    llm_seconds = time.time() - start_time

    parsed = [
        (prediction, label)
        for prediction, label in zip(llm_predictions, eval_labels)
        if prediction is not None
    ]
    llm_accuracy = (
        float(np.mean([prediction == label for prediction, label in parsed]))
        if parsed
        else 0.0
    )
    logger.info(
        f"[{name}] llm {llm_accuracy:.4f} on {len(parsed)}/{len(eval_labels)} parsed  "
        f"({llm_seconds:.0f}s)"
    )

    return {
        "n_eval": len(eval_labels),
        "n_train": len(train_labels),
        "n_classes": len(set(eval_labels)),
        "majority": float(max(np.bincount(np.asarray(eval_labels)) / len(eval_labels))),
        "probe_acc": probe_accuracy,
        "embed_seconds": embed_seconds,
        "probe_fit_seconds": probe_seconds,
        "llm_acc": llm_accuracy,
        "llm_parsed": len(parsed),
        "llm_seconds": llm_seconds,
        "llm_raw_sample": llm_answers[:5],
    }


def imdb_prompt(review: str) -> str:
    return (
        f"Is the sentiment of this movie review positive or negative? "
        f"Answer with one word.\n\nReview: {review}\n\nAnswer:"
    )


def parse_sentiment(answer: str) -> int | None:
    """1 for positive, 0 for negative, None when the answer names neither."""
    if "positive" in answer.lower() and "negative" not in answer.lower():
        return 1
    if "negative" in answer.lower():
        return 0
    return None


def scotus_prompt(opinion: str) -> str:
    return (
        "Classify this US Supreme Court opinion into one of these issue areas. "
        f"Answer with the number only.\n\n{SCOTUS_MENU}\n\nOpinion: {opinion}\n\nAnswer:"
    )


def parse_area(answer: str) -> int | None:
    """The first number in range picks the area; otherwise an area named in full."""
    numbers = "".join(ch if ch.isdigit() else " " for ch in answer).split()
    for number in numbers:
        area_number = int(number)
        if 1 <= area_number <= len(SCOTUS_AREAS):
            return area_number - 1
    lowered = answer.lower()
    for i, area in enumerate(SCOTUS_AREAS):
        if area.lower() in lowered:
            return i
    return None


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {
        "model": MODEL,
        "embedder": EMBEDDER,
        "max_tokens": MAX_TOKENS,
    }

    # ---------- IMDB: the same 200 items 02 already has LLM judgements for ----------
    imdb = load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=0)
    imdb_rows = imdb.select(range(N_EVAL + N_TRAIN))
    imdb_texts = [row["text"][:IMDB_CHARS] for row in imdb_rows]
    imdb_labels = [int(row["label"]) for row in imdb_rows]
    results["imdb"] = run(
        "imdb",
        imdb_texts[N_EVAL:],
        imdb_labels[N_EVAL:],
        imdb_texts[:N_EVAL],
        imdb_labels[:N_EVAL],
        imdb_prompt,
        parse_sentiment,
        8,
    )

    # ---------- SCOTUS: long documents, 13 classes ----------
    scotus_train = load_dataset("coastalcph/lex_glue", "scotus", split="train").shuffle(
        seed=0
    )
    scotus_test = load_dataset("coastalcph/lex_glue", "scotus", split="test").shuffle(
        seed=0
    )
    train_rows = scotus_train.select(range(N_TRAIN))
    eval_rows = scotus_test.select(range(N_EVAL))
    scotus_train_texts = [row["text"][:SCOTUS_CHARS] for row in train_rows]
    scotus_train_labels = [int(row["label"]) for row in train_rows]
    scotus_eval_texts = [row["text"][:SCOTUS_CHARS] for row in eval_rows]
    scotus_eval_labels = [int(row["label"]) for row in eval_rows]

    scotus_result = run(
        "scotus",
        scotus_train_texts,
        scotus_train_labels,
        scotus_eval_texts,
        scotus_eval_labels,
        scotus_prompt,
        parse_area,
        8,
    )
    scotus_result["areas"] = SCOTUS_AREAS
    results["scotus"] = scotus_result
    results["scotus_chars"] = SCOTUS_CHARS
    results["imdb_chars"] = IMDB_CHARS

    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    logger.info(f"wrote {OUT}")


if __name__ == "__main__":
    main()
