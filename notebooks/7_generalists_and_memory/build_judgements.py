"""Generate the judgement cache that `01_generalist_and_head` reads.

Students do not run this — they load the published `judgements.json` and do the analysis on
a CPU in seconds. It is here so the generation is inspectable and reproducible, and so you
can point it at a different model or a different corpus.

    ollama serve                      # in another terminal
    uv run python build_judgements.py

Two things it produces, both on IMDB reviews with known labels:

- **direct**: the model's own sentiment call per review, for agreement against ground truth
- **pairwise**: "which of these two is more positive", asked **twice per pair** with the
  order swapped, which is what makes position bias measurable
"""

import json
import time
from pathlib import Path
from typing import TypedDict

import requests
from datasets import load_dataset
from loguru import logger

MODEL = "qwen3.6:35b"
URL = "http://localhost:11434/api/generate"
N_DIRECT = 200
N_PAIRS = 120
MAX_CHARS = 1200
OUT = Path(__file__).parent / "data" / "judgements.json"


class DirectJudgement(TypedDict):
    """One review, the model's sentiment call on it, and the true label."""

    i: int
    truth: int
    raw: str
    pred: int | None
    n_chars: int


class PairwiseJudgement(TypedDict):
    """One positive and one negative review, compared in both orders."""

    pos: int
    neg: int
    pos_first: str | None
    neg_first: str | None
    n_chars_pos: int
    n_chars_neg: int


def ask(prompt: str, n_predict: int = 8) -> str:
    response = requests.post(
        URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"num_predict": n_predict, "temperature": 0.0},
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def parse_label(answer: str) -> int | None:
    lowered = answer.lower()
    if "positive" in lowered and "negative" not in lowered:
        return 1
    if "negative" in lowered and "positive" not in lowered:
        return 0
    return None


def parse_choice(answer: str) -> str | None:
    upper = answer.strip().upper()
    for letter in ("A", "B"):
        if (
            upper.startswith(letter)
            or f" {letter}" in upper[:6]
            or f"({letter})" in upper[:6]
        ):
            return letter
    return None


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imdb = load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=0)

    reviews: list[str] = []
    labels: list[int] = []
    for row in imdb:
        if len(reviews) >= max(N_DIRECT, N_PAIRS * 2):
            break
        reviews.append(row["text"][:MAX_CHARS])
        labels.append(int(row["label"]))

    start_time = time.time()
    direct_judgements: list[DirectJudgement] = []
    for i in range(N_DIRECT):
        answer = ask(
            f"Is the sentiment of this movie review positive or negative? "
            f"Answer with one word.\n\nReview: {reviews[i]}\n\nAnswer:"
        )
        direct_judgements.append(
            {
                "i": i,
                "truth": labels[i],
                "raw": answer,
                "pred": parse_label(answer),
                "n_chars": len(reviews[i]),
            }
        )
        if (i + 1) % 25 == 0:
            logger.info(f"direct {i + 1}/{N_DIRECT}  ({time.time() - start_time:.0f}s)")

    # pairs with one positive and one negative, so there is a ground-truth answer
    positive_indices = [i for i, label in enumerate(labels) if label == 1]
    negative_indices = [i for i, label in enumerate(labels) if label == 0]
    pairs = list(zip(positive_indices[:N_PAIRS], negative_indices[:N_PAIRS]))

    def compare(first: int, second: int) -> str | None:
        return parse_choice(
            ask(
                "Two movie reviews are given. Which one is more positive about the film? "
                "Answer with a single letter, A or B.\n\n"
                f"A: {reviews[first]}\n\nB: {reviews[second]}\n\nAnswer:"
            )
        )

    pairwise_judgements: list[PairwiseJudgement] = []
    for j, (positive_index, negative_index) in enumerate(pairs):
        # order 1: positive shown as A, so the correct answer is "A".
        # order 2: the same pair, swapped, so the correct answer is "B".
        pairwise_judgements.append(
            {
                "pos": positive_index,
                "neg": negative_index,
                "pos_first": compare(positive_index, negative_index),
                "neg_first": compare(negative_index, positive_index),
                "n_chars_pos": len(reviews[positive_index]),
                "n_chars_neg": len(reviews[negative_index]),
            }
        )
        if (j + 1) % 20 == 0:
            logger.info(
                f"pairs {j + 1}/{len(pairs)}  ({time.time() - start_time:.0f}s)"
            )

    OUT.write_text(
        json.dumps(
            {
                "model": MODEL,
                "n_direct": N_DIRECT,
                "n_pairs": len(pairs),
                "max_chars": MAX_CHARS,
                "direct": direct_judgements,
                "pairwise": pairwise_judgements,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    logger.info(
        f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB) "
        f"in {time.time() - start_time:.0f}s"
    )


if __name__ == "__main__":
    main()
