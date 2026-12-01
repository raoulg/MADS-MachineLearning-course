"""The length in tokens of every SCOTUS opinion, for the histogram of notebook 4.1.4.

Tokenizes the 7800 opinions of `coastalcph/lex_glue` (config `scotus`, at a fixed
revision; splits train, validation and test) with the tokenizer of `bge-large-en-v1.5`
and stores, per opinion, its split, its index in that split, its length in tokens and its
length in words in `results/token_lengths.json`:

    uv run python notebooks/4_language/token_lengths.py          # all 7800 opinions
    uv run python notebooks/4_language/token_lengths.py --test   # 17 per split, into results/test/

A length in tokens counts the two special tokens the encoder adds to every text (`[CLS]`
at the start, `[SEP]` at the end), so it is the length the encoder would have to read; an
opinion fits in the context window when that length is at most 512. A word is a piece of
text between spaces.
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

ENCODER = "BAAI/bge-large-en-v1.5"
SOURCE = "coastalcph/lex_glue"
SOURCE_REVISION = "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c"
SPLITS = ("train", "validation", "test")
RESULTS = Path(__file__).parent / "results"


def lengths(limit: int = 0) -> list[dict]:
    """One row per opinion: split, index in the split, tokens and words."""
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    assert tokenizer is not None
    tokenizer.model_max_length = (
        10**9
    )  # count every token, without the warning above 512
    rows = []
    for split in SPLITS:
        data = load_dataset(SOURCE, "scotus", split=split, revision=SOURCE_REVISION)
        if limit:
            data = data.select(range(limit))
        texts = list(data["text"])
        ids = tokenizer(texts)["input_ids"]
        rows += [
            {"split": split, "idx": i, "tokens": len(t), "words": len(text.split())}
            for i, (t, text) in enumerate(zip(ids, texts))
        ]
        print(f"{split:>10s}: {len(texts):5d} opinions")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--test",
        action="store_true",
        help="a few opinions per split, into results/test/",
    )
    test = parser.parse_args().test
    out = RESULTS / "test" if test else RESULTS
    out.mkdir(parents=True, exist_ok=True)
    rows = lengths(limit=17 if test else 0)
    (out / "token_lengths.json").write_text(json.dumps(rows), encoding="utf-8")
    tokens = sorted(r["tokens"] for r in rows)
    fit = sum(t <= 512 for t in tokens) / len(tokens)
    print(
        f"{len(rows)} opinions; median {tokens[len(tokens) // 2]} tokens; "
        f"{fit:.1%} fit in 512; stored in {out / 'token_lengths.json'}"
    )
