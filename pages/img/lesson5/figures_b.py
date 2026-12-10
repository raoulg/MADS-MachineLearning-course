# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets",
#     "pillow",
# ]
# ///
"""Images for part b of the lesson 5 slides (parts 3 and 4: collapse, masking).

Run from the repository root:

    uv run pages/img/lesson5/figures_b.py

Writes `b_tile.png` next to this file: one EuroSAT tile (blanchon/EuroSAT_RGB, train split,
the first tile of the class named in `CLASS`), scaled from 64 to 384 pixels. The slides
`mask` and `input-or-vector` cut it into a grid of patches and hatch some of them.

The charts of the slides `loss-and-spread` and `choose-on-probe` are inline SVG in the deck,
drawn from the runs of notebook 5.2 (`notebooks/5_unsupervised/02_selfsupervised.ipynb`,
its own code and settings, seed 42).
"""

from pathlib import Path

from datasets import load_dataset
from PIL import Image

HERE = Path(__file__).resolve().parent
CLASS = "Highway"
SIZE = 384


def main() -> None:
    train = load_dataset("blanchon/EuroSAT_RGB", split="train")
    label = train.features["label"].names.index(CLASS)
    k = next(i for i, y in enumerate(train["label"]) if y == label)
    tile = (
        train[k]["image"].convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    )
    tile.save(HERE / "b_tile.png")
    print(f"b_tile.png: train row {k}, class {CLASS}")


if __name__ == "__main__":
    main()
