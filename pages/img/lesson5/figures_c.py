# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "pillow",
# ]
# ///
"""Images for part 5 and 6 of the lesson 5 slides (pages/presentaties/les5.html).

Run from the repository root:

    uv run pages/img/lesson5/figures_c.py [path/to/images_all.npz]

Writes `c_clevr.png` next to this file: one CLEVR image with ten objects, for the slide
`frozen-head`.

Data: the CLEVR counting images of the count probe (`design/count-probe/`), stored as
an `.npz` with `x` (uint8 images, 224 x 224 x 3) and `y` (class 0 to 7, for 3 to 10
objects). The path is the first argument; without one the probe's scratch output is
read. The charts of these slides are inline SVG in the deck, drawn from the numbers in
`design/count-probe/label_results.json` and `mix_results.json`.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT = Path(
    "/private/tmp/claude-501/s/704045320616/scratchpad/probe/out/images_all.npz"
)
TEN_OBJECTS = 7  # class 7 is "10"
INDEX = 0  # the first image with ten objects


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    data = np.load(source)
    y = data["y"]
    k = int(np.flatnonzero(y == TEN_OBJECTS)[INDEX])
    image = Image.fromarray(data["x"][k])
    image.save(HERE / "c_clevr.png", optimize=True)
    print(f"c_clevr.png: image {k} of {len(y)}, {y[k] + 3} objects")


if __name__ == "__main__":
    main()
